#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Summarize the records scripts/reproduce.py wrote: one table of runs, then each system's spread.

    python3 scripts/summarize_runs.py results/reproduce/quick_civil_comments.jsonl
    python3 scripts/summarize_runs.py results/reproduce/full_*.jsonl --markdown

Prints, for each file, one line per run (rows trained, each system's accuracy, headline label F1,
paired accuracy difference from the baseline, output tokens per decision, seconds), then per
system the mean, standard deviation and range of accuracy and headline F1 over the runs, then per
system weighted F1 beside seconds and output tokens per decision: the numbers the Evaluate step's
tradeoff plot draws. Needs only the standard library.

Seconds per decision is each request's time to its reply under the pass's load, so a pass served many
rows at once (the prompted student and LoRA on vLLM) shows longer seconds than one served a row at a
time (aLoRA through transformers), even at the same output tokens.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path


def fmt(x, nd=1):
    return "" if x is None else f"{x:.{nd}f}"


def spread(values, nd=1):
    v = [x for x in values if x is not None]
    if not v:
        return "", "", ""
    sd = statistics.stdev(v) if len(v) > 1 else 0.0
    return f"{statistics.mean(v):.{nd}f}", f"{sd:.{nd}f}", f"{min(v):.{nd}f} to {max(v):.{nd}f}"


def table(rows, header, markdown):
    if markdown:
        out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    else:
        widths = [max(len(str(x)) for x in [h] + [r[i] for r in rows]) for i, h in enumerate(header)]
        out = ["  ".join(str(h).ljust(w) for h, w in zip(header, widths))]
        out += ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)) for r in rows]
    return "\n".join(out)


def summarize(path, markdown):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not records:
        return f"{path}: no runs recorded"
    head = records[0]["scores"]["headline_label"]
    systems = []
    for r in records:
        for name in r["scores"]["systems"]:
            if name not in systems:
                systems.append(name)
    lines = [f"{path}: {len(records)} runs, {records[0]['task']}, recipe {records[0]['recipe']}, "
             f"{records[0]['machine']}, commit {records[0]['commit']}"]
    run_rows = []
    for r in records:
        sc = r["scores"]["systems"]
        cells = [r["run"], r["name"], (r.get("training") or {}).get("rows", "")]
        for name in systems:
            s = sc.get(name) or {}
            cells += [fmt(s.get("accuracy")), fmt((s.get("f1") or {}).get(head)), fmt(s.get("diff")), fmt(s.get("tokens"))]
        cells.append(r["seconds"]["total"])
        run_rows.append(cells)
    header = ["run", "name", "rows trained"]
    for name in systems:
        header += [f"{name} acc", f"{name} F1 {head}", f"{name} diff", f"{name} tokens"]
    header.append("seconds")
    lines.append(table(run_rows, header, markdown))
    lines.append("")
    spread_rows = []
    for name in systems:
        acc = [(r["scores"]["systems"].get(name) or {}).get("accuracy") for r in records]
        f1 = [((r["scores"]["systems"].get(name) or {}).get("f1") or {}).get(head) for r in records]
        diff = [(r["scores"]["systems"].get(name) or {}).get("diff") for r in records]
        spread_rows.append([name, sum(x is not None for x in acc), *spread(acc), *spread(f1), *spread(diff)[:1]])
    lines.append(table(spread_rows, ["system", "runs", "accuracy mean", "sd", "range",
                                     f"F1 {head} mean", "sd", "range", "diff from baseline, mean"], markdown))
    lines.append("")
    cost_rows = []
    for name in systems:
        got = [r["scores"]["systems"].get(name) or {} for r in records]
        wf1, sec, tok = ([g.get(k) for g in got] for k in ("weighted_f1", "seconds", "tokens"))
        cost_rows.append([name, sum(x is not None for x in wf1), *spread(wf1), *spread(sec, 3), *spread(tok)])
    lines.append(table(cost_rows, ["system", "runs", "weighted F1 mean", "sd", "range", "seconds per decision mean", "sd",
                                   "range", "output tokens per decision mean", "sd", "range"], markdown))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--markdown", action="store_true", help="print Markdown tables")
    a = ap.parse_args()
    print("\n\n".join(summarize(f, a.markdown) for f in a.files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
