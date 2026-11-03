#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Write each demo task's recorded test split as a file to upload in the Evaluate step's test set, and,
for a task whose example flow has no examples (answerability), its recorded seeds as a file to upload
in the seed box (``demo/seed_sets/<task>_seeds.jsonl``). The test files are JSONL in the seed box's
shape (``label`` and the task's input, the documents message first for a conversation task), and the
same rows as CSV.

The rows are the split's ``full`` test with text, so the files go under ``demo/test_sets/``,
which git ignores like the ``full`` directories. Uploading a file gives the same rows as the panel's
"Use it", recorded as uploaded.

    env/bin/python scripts/export_test_sets.py [--tasks answerability civil_comments] [--sample N]

``--sample N`` also writes ``<task>_test_sample<N>.jsonl`` and ``.csv``: N rows of the test drawn per
label in proportion (``--seed``, 0 by default), for showing the pipeline on a laptop, where the
prompted student thinking on every row of a full test takes too long. A sample this small shows the
steps, not a result: on 100 rows a 95% interval is about 10 points either side.
"""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from prompt2adapter.pipeline import runs
from prompt2adapter.serve import loop

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "demo" / "test_sets"
SEEDS_OUT = REPO / "demo" / "seed_sets"


def upload_row(c, r):
    """A test row as the upload expects it: its id, label and input, documents first."""
    out = {"id": r["id"], "label": r["label"]}
    if c.render == "conversation":
        docs = [m for m in r["messages"] if m["role"] == "documents"]
        out["messages"] = docs + [m for m in r["messages"] if m["role"] != "documents"]
    else:
        out.update({f: r[f] for f in c.input_fields})
    return out


def csv_row(c, r):
    """The same row as a CSV line: label, then question, documents and conversation for a
    conversation task (as the seed box's CSV reads them), or one column per field."""
    if c.render != "conversation":
        return {"id": r["id"], "label": r["label"], **{f: r[f] for f in c.input_fields}}
    docs = next((m["content"] for m in r["messages"] if m["role"] == "documents"), [])
    turns = [m for m in r["messages"] if m["role"] != "documents"]
    return {"id": r["id"], "label": r["label"], "question": turns[-1]["content"],
            "documents": "\n\n".join(docs),
            "conversation": "\n".join(f"{m['role']}: {m['content']}" for m in turns[:-1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["answerability", "civil_comments"])
    ap.add_argument("--sample", type=int, help="also a sample of this many rows, drawn per label in proportion")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for task in a.tasks:
        dirs = loop.split_dirs(task)
        if dirs is None:
            print(f"{task}: no recorded split with text")
            continue
        full, _ = dirs
        c = _contract_of(task)
        rows = [r for r in runs.read_jsonl(full / "test.jsonl") if r.get("label") in c.label_names]
        out = [upload_row(c, r) for r in rows]
        runs.write_jsonl(OUT / f"{task}_test.jsonl", out)
        write_csv(OUT / f"{task}_test.csv", [csv_row(c, r) for r in rows])
        if a.sample and a.sample < len(rows):
            picked = sample(rows, a.sample, a.seed)
            name = f"{task}_test_sample{a.sample}"
            runs.write_jsonl(OUT / f"{name}.jsonl", [upload_row(c, r) for r in picked])
            write_csv(OUT / f"{name}.csv", [csv_row(c, r) for r in picked])
            print(f"{task}: a sample of {len(picked)}, {dict(sorted(Counter(r['label'] for r in picked).items()))}, "
                  f"to {OUT.relative_to(REPO)}/{name}.jsonl and .csv")
        labels = {}
        for r in rows:
            labels[r["label"]] = labels.get(r["label"], 0) + 1
        print(f"{task}: {len(rows)} rows, {len(labels)} labels, to {OUT.relative_to(REPO)}/{task}_test.jsonl and .csv")
        # The recorded seeds, as a file the seed box accepts, for a task whose flow has no examples.
        seeds = [r for r in runs.read_jsonl(full / "seed.jsonl") if r.get("label") in c.label_names] if (full / "seed.jsonl").exists() else []
        if seeds and not _flow_examples(task):
            SEEDS_OUT.mkdir(parents=True, exist_ok=True)
            runs.write_jsonl(SEEDS_OUT / f"{task}_seeds.jsonl", [upload_row(c, r) for r in seeds])
            print(f"{task}: {len(seeds)} seeds, {dict(sorted(Counter(r['label'] for r in seeds).items()))}, "
                  f"to {SEEDS_OUT.relative_to(REPO)}/{task}_seeds.jsonl")


def write_csv(path, lines):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)


def sample(rows, n, seed=0):
    """``n`` rows drawn per label in proportion to the test, kept in the test's order, so the
    sample's label balance is the test's."""
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    shares = {label: round(n * len(g) / len(rows)) for label, g in by_label.items()}
    # Rounding may leave the total off by one; the largest label absorbs it.
    shares[max(by_label, key=lambda label: len(by_label[label]))] += n - sum(shares.values())
    rng = random.Random(seed)
    keep = {r["id"] for label, g in sorted(by_label.items()) for r in rng.sample(g, min(shares[label], len(g)))}
    return [r for r in rows if r["id"] in keep]


def _flow_examples(task):
    import yaml

    return (yaml.safe_load((REPO / "demo" / "flows" / f"{task}.yaml").read_text()) or {}).get("examples") or []


def _contract_of(task):
    """The task's contract, from its example flow on the task page (demo/flows)."""
    import yaml

    from prompt2adapter.serve import samples

    return samples.contract_of(yaml.safe_load((REPO / "demo" / "flows" / f"{task}.yaml").read_text()))


if __name__ == "__main__":
    main()
