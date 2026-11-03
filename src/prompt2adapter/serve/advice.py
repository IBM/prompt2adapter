# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Recommendations after Evaluate: what to try next to improve the adapters, drafted by the header's
teacher from what the run measured.

``facts(run)`` gathers what the run knows, from files only (no model): the scores of every system
on the test set (the cached table), recall by label, the rows each adapter trained on (their count,
labels and where the labels came from, from ``train/rows_summary.json`` and the review), the
seeds, and where the adapters go wrong: the test rows grouped by label and, for a conversation
task, by whether they come with documents, each group with each system's accuracy. Groups come from
the rows' own content, never from a test row's text, which is not sent.

``request(c, facts)`` is the prompt the teacher answers. It is told what the system can change
(more rows, other seeds, notes for the writers, review modes, the label definitions, the baseline
prompt) and asked for a few concrete recommendations, each with the number it rests on. The reply
is saved to ``<run>/evaluate/advice.json`` with the facts it was given, so the page can show it
again and say when the scores have changed since.
"""

import collections
import json
import time

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render, runs
from prompt2adapter.serve import review as review_mod
from prompt2adapter.serve import seeds as seeds_mod
from prompt2adapter.serve import testset as testset_mod


def _path(run):
    return run / "evaluate" / "advice.json"


def _group(c, row):
    if c.render != "conversation":
        return row["label"]
    return f"{row['label']}, {'with documents' if render.documents_of(row) else 'no documents'}"


def facts(run):
    """What the run measured, for the teacher and for the page."""
    from prompt2adapter.serve import compare

    c = contract_mod.load(run / "contract.yaml")
    table = compare.cached_table(run)
    rows = [r for r in table["rows"] if r["subset"] == "all"]
    systems = [{"system": r["name"], "accuracy": r["accuracy"], "weighted_f1": r["weighted_f1"], "f1": r["f1"],
                "recall": r.get("recall"), "output_tokens": r["tokens"], "seconds": r["seconds"]} for r in rows]
    # Accuracy by group of test rows, for every system that has predictions.
    test = testset_mod.rows(run)
    groups = collections.defaultdict(list)
    for r in test:
        groups[_group(c, r)].append(r["id"])
    from prompt2adapter.pipeline import bases as bases_mod

    preds = {}
    for f in sorted((run / "predictions" / "test").glob("*.jsonl")):
        # <base>.<name>.jsonl, where a base name holds dots (granite-4.2-8b), as the report reads it.
        base = next((b for b in sorted(bases_mod.BASES, key=len, reverse=True) if f.stem.startswith(b + ".")), None)
        name = f.stem[len(base) + 1:] if base else f.stem.rpartition(".")[2]
        preds[name] = {p["id"]: p["prediction"] for p in runs.read_jsonl(f)}
    truth = {r["id"]: r["label"] for r in test}
    by_group = []
    for g, ids in sorted(groups.items()):
        entry = {"group": g, "rows": len(ids)}
        for name, p in preds.items():
            entry[name] = round(100 * sum(p.get(i) == truth[i] for i in ids) / len(ids), 1)
        by_group.append(entry)
    summary = run / "train" / "rows_summary.json"
    trained = json.loads(summary.read_text()) if summary.exists() else None
    review = review_mod.counts(run) if (run / "review.json").exists() else None
    kept = seeds_mod.kept(run, c) if seeds_mod.path(run).exists() else []
    seed_groups = dict(collections.Counter(_group(c, r) for r in kept))
    return {"task": c.name, "description": c.description, "labels": c.label_names, "headline_label": c.headline_label,
            "test": {"rows": len(test), "groups": {e["group"]: e["rows"] for e in by_group}},
            "systems": systems, "accuracy_by_group": by_group, "trained_on": trained, "review": review,
            "seeds": {"kept": len(kept), "groups": seed_groups}, "scored_at": table.get("cached_at")}


def request(c, f):
    return f"""You are advising a person who is training small adapters to make one decision, so that an adapter can stand in for a large prompted model. Recommend what they should try next to improve the adapters' scores on their test set.

The task: {c.description}
Labels: {', '.join(c.label_names)}. The headline label, the one that matters most: {c.headline_label or 'none'}.

What the system lets them change, before training again:
- generate more training rows from the seeds (the three teachers write and label them), in any number;
- add, edit or remove seeds, the examples the writers imitate (they can write their own);
- give the writers a note, for example to write harder cases of one label;
- review the generated rows (every row, only the rows the teachers disagree on, or none), and relabel or remove rows;
- add a rule to a label's definition when rows show it is unclear;
- the prompt of the prompted baseline (which does not change the adapters).

What was measured (JSON):
{json.dumps(f, indent=1)}

The prompted student with thinking on is the baseline the adapters are compared against. "accuracy_by_group" is each system's accuracy on groups of test rows; read it for where the adapters fall behind the baseline. "trained_on" is the rows the adapters trained on.

Write 3 to 5 recommendations, most useful first. For each: one sentence saying what to do, then one or two sentences saying why, citing the numbers above it rests on. Be concrete (how many rows, what kind of rows, which label). Do not recommend anything the system cannot do, and do not invent numbers. Write plain text, a numbered list, no headings."""


def load(run):
    path = _path(run)
    return json.loads(path.read_text()) if path.exists() else None


def save(run, text, model, f):
    out = {"text": text, "model": model, "facts": f, "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _path(run).parent.mkdir(parents=True, exist_ok=True)
    _path(run).write_text(json.dumps(out, indent=1))
    return out
