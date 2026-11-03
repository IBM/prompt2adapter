# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""put the task's test, dev and seed rows in the run, as full rows the other steps read.

The example tasks have splits built by scripts under ``scripts/`` and recorded under ``data/<task>/``
as ids and labels (docs/data/). Their ``--full-out`` writes the same rows with text; this
step copies those into ``<run>/splits/``, checks them against the contract, and checks that the
ids match the recorded split, so a run cannot quietly use a different one.

For a user's own labeled examples, ``--examples`` splits them: test first (never seen by generation
or training), then dev, with seeds drawn from dev only.

    python -m prompt2adapter.pipeline.splits --run RUN --full DIR --recorded data/mtrag_answerability_v3
    python -m prompt2adapter.pipeline.splits --run RUN --examples examples.jsonl
"""

import argparse
import collections
import json
import random

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import runs

NAMES = ("test", "dev", "seed")


def from_full(run, full_dir, recorded_dir, labeled_only=False, dev_from="dev", names=NAMES):
    """With ``labeled_only``, rows whose label is not one of the contract's are left out and
    counted: the answerability split keeps PARTIAL, UNDERSPECIFIED and CONVERSATIONAL rows with no
    binary label, which the binary task does not score.

    ``dev_from="seed"`` makes the run's dev the seed rows: what a user who brings a handful of
    labeled examples has. The split's larger dev is then not copied into the run, so nothing in it
    reads that dev.

    ``names`` limits which parts are copied: a demo run takes ``("test",)``, since its seeds and
    dev are only the rows the person sees in the seed box."""
    c = contract_mod.load(run / "contract.yaml")
    counts = {}
    for name in names:
        source = dev_from if name == "dev" else name
        rows = runs.read_jsonl(full_dir / f"{source}.jsonl")
        if recorded_dir is not None:
            want = [r["id"] for r in runs.read_jsonl(recorded_dir / f"{source}.ids.jsonl")]
            got = [r["id"] for r in rows]
            if want != got:
                raise SystemExit(f"{name}: the full rows' ids differ from {recorded_dir / (source + '.ids.jsonl')}")
        left_out = 0
        if labeled_only:
            kept = [r for r in rows if r.get("label") in c.label_names]
            left_out, rows = len(rows) - len(kept), kept
        contract_mod.validate(c, rows)
        runs.write_jsonl(run / "splits" / f"{name}.jsonl", rows)
        labels = collections.Counter(str(r["label"]) for r in rows)
        counts[name] = {"rows": len(rows), "labels": dict(sorted(labels.items()))}
        if source != name:
            counts[name]["from"] = source
        if labeled_only:
            counts[name]["left_out_without_label"] = left_out
    return counts


def from_examples(run, examples, test_frac=0.5, seeds_per_label=8, seed=0):
    """Split a user's labeled examples, stratified by label. Small sets get half for test, since
    nothing is reported without a test set labeled by people (What the user provides)."""
    c = contract_mod.load(run / "contract.yaml")
    contract_mod.validate(c, examples)
    rng = random.Random(seed)
    by_label = collections.defaultdict(list)
    for r in examples:
        by_label[r["label"]].append(r)
    test, dev = [], []
    for label in sorted(by_label):
        rows = sorted(by_label[label], key=lambda r: r["id"])
        rng.shuffle(rows)
        k = round(len(rows) * test_frac)
        test += rows[:k]
        dev += rows[k:]
    seeds = []
    for label in sorted(by_label):
        pool = [r for r in dev if r["label"] == label]
        seeds += rng.sample(pool, min(seeds_per_label, len(pool)))
    counts = {}
    for name, rows in zip(NAMES, (test, dev, seeds)):
        rows.sort(key=lambda r: r["id"])
        runs.write_jsonl(run / "splits" / f"{name}.jsonl", rows)
        counts[name] = {"rows": len(rows), "labels": dict(sorted(collections.Counter(r["label"] for r in rows).items()))}
    return counts


def main(argv=None):
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=runs.run_dir)
    ap.add_argument("--full", type=Path, help="dir of full test/dev/seed rows written by a split script")
    ap.add_argument("--recorded", type=Path, help="the recorded split under data/ to check ids against")
    ap.add_argument("--examples", type=Path, help="a user's labeled examples, JSONL with id and label")
    a = ap.parse_args(argv)
    if bool(a.full) == bool(a.examples):
        ap.error("pass exactly one of --full or --examples")
    counts = (from_full(a.run, a.full, a.recorded) if a.full else
              from_examples(a.run, runs.read_jsonl(a.examples)))
    runs.write_json(a.run / "splits" / "counts.json", counts)
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
