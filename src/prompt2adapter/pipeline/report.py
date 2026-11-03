# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""the report, every adapter against the prompted baseline on test, with the data's path.

Reads every ``predictions/test/<base>.<name>.jsonl`` and the counts each earlier step wrote, and
writes ``report.md`` and ``report.json``: per base, the prompted baseline and each adapter with
intervals, each adapter's paired difference from the baseline, and the row counts generated,
filtered, annotated and used. Where the test rows carry ``train_overlap`` (test rows close to the
run's own training rows), the rows without it are reported too.

    python -m prompt2adapter.pipeline.report --run RUN
"""

import argparse
import collections
import glob
import json
from pathlib import Path

from prompt2adapter.pipeline import bases as bases_mod
from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import runs, score


def _load(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def _person_count(run):
    from prompt2adapter.stages.annotation import tasks

    return len(tasks.person_labels(run))


def build(run):
    c = contract_mod.load(run / "contract.yaml")
    test = runs.read_jsonl(run / "splits" / "test.jsonl")
    subsets = {"all": test}
    # A demo run's test is chosen after training, so rows close to the training data are flagged
    # rather than kept out of it (serve/evaluate.mark_overlap); they are scored both ways.
    if any(r.get("train_overlap") for r in test):
        subsets["no_train_overlap"] = [r for r in test if not r.get("train_overlap")]
    preds = collections.defaultdict(dict)
    usage = collections.defaultdict(dict)
    for path in sorted(glob.glob(str(run / "predictions" / "test" / "*.jsonl"))):
        # The file is <base>.<name>.jsonl, and a base name can hold dots (granite-4.2-8b), so the
        # base is the longest known one the file name starts with; each prediction also records it.
        stem = Path(path).stem
        base = next((b for b in sorted(bases_mod.BASES, key=len, reverse=True) if stem.startswith(b + ".")), None)
        if base is None:
            base, _, name = stem.rpartition(".")
        else:
            name = stem[len(base) + 1:]
        records = runs.read_jsonl(path)
        preds[base][name] = {p["id"]: p["prediction"] for p in records}
        usage[base][name] = {p["id"]: p for p in records if p.get("completion_tokens") is not None}
    results = {}
    for base, by_name in preds.items():
        results[base] = {}
        # The baseline every other prediction is paired against: the prompted student with thinking
        # on, the headline, else without.
        baseline = next((n for n in ("prompt_thinking", "prompt") if n in by_name), None)
        for subset, rows in subsets.items():
            ids = {r["id"] for r in rows}
            entry = {name: {**score.score(rows, p, c.label_names),
                            **score.cost(u for i, u in usage[base][name].items() if i in ids)}
                     for name, p in by_name.items()}
            if baseline:
                for name, p in by_name.items():
                    if name != baseline:
                        entry[name]["against_prompt"] = score.paired(rows, p, by_name[baseline], c.label_names)
                        entry[name]["against_prompt"]["baseline"] = baseline
                        cost_vs = score.paired_cost({i: u for i, u in usage[base][name].items() if i in ids},
                                                    {i: u for i, u in usage[base][baseline].items() if i in ids})
                        if cost_vs:
                            entry[name]["against_prompt"]["cost"] = cost_vs
            results[base][subset] = entry
    counts = {
        "splits": _load(run / "splits" / "counts.json"),
        "filtered": _load(run / "filtered" / "report.json"),
        "marked": _load(run / "marked_summary.json"),
        "annotated": _person_count(run),
        "train": _load(run / "train" / "rows_summary.json"),
    }
    return c, results, counts


def markdown(c, results, counts):
    lines = [f"# Report: {c.name}", "", c.description, ""]
    f, m, t = counts.get("filtered") or {}, counts.get("marked") or {}, counts.get("train") or {}
    lines += ["## Data", "",
              "| step | rows |", "|---|---:|",
              f"| generated | {f.get('generated', 'none')} |",
              *[f"| removed by {k} | {v} |" for k, v in (f.get("removed") or {}).items()],
              f"| kept after filters | {(f.get('kept') or {}).get('rows', 'none')} |",
              f"| marked for a person | {m.get('marked', 'none')} |",
              f"| annotated | {counts.get('annotated', 0)} |",
              f"| used for training | {t.get('rows', 'none')} |", ""]
    for base, by_subset in results.items():
        for subset, entry in by_subset.items():
            lines += [f"## {base}, test ({subset})", "",
                      "| model | n | accuracy | 95% CI | weighted F1 | 95% CI | "
                      + " | ".join(f"F1 {l}" for l in c.label_names)
                      + " | Δ accuracy vs baseline | Δ weighted F1 |"
                      + (f" Δ F1 {c.headline_label} |" if c.headline_label else "")
                      + " McNemar p | output tokens per decision | seconds per decision |",
                      "|---|---:|---:|---|---:|---|" + "---:|" * len(c.label_names) + "---|---|"
                      + ("---|" if c.headline_label else "") + "---:|---:|---:|"]
            for name in sorted(entry, key=lambda n: (n not in ("prompt_thinking", "prompt"), n)):
                s = entry[name]
                vs = s.get("against_prompt")

                def delta(k):
                    return f"{vs[k]['diff']:+.1f} [{vs[k]['ci95'][0]:+.1f}, {vs[k]['ci95'][1]:+.1f}]" if vs else "none"

                p = f"{vs['mcnemar']['p']:.4f}" if vs else "none"
                cost = s.get("cost") or {}
                tokens = cost.get("completion_tokens_mean", "none")
                seconds = cost.get("seconds_mean", "none")
                lines.append(f"| {name} | {s['n']} | {s['accuracy']} | {s['ci95']['accuracy']} | {s['weighted_f1']} | "
                             f"{s['ci95']['weighted_f1']} | " + " | ".join(str(s['f1'].get(l, 'none')) for l in c.label_names)
                             + f" | {delta('accuracy')} | {delta('weighted_f1')} |"
                             + (f" {delta('f1:' + c.headline_label)} |" if c.headline_label else "")
                             + f" {p} | {tokens} | {seconds} |")
            lines.append("")
    lines += ["The baseline is the prompted student with thinking on (prompt_thinking) where the run has it, else "
              "without. Tokens and seconds are means per decision, where the predictions recorded them; seconds are each "
              "request's own inference time in a batched run.", "",
              "Intervals are bootstrapped over groups; a difference is claimed only where its interval excludes 0 "
              "and the paired test agrees, from at least two training runs (Measuring whether it works).", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=runs.run_dir)
    a = ap.parse_args(argv)
    c, results, counts = build(a.run)
    runs.write_json(a.run / "report.json", {"results": results, "counts": counts})
    (a.run / "report.md").write_text(markdown(c, results, counts))
    print((a.run / "report.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
