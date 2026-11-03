# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The measures beside accuracy that say where an adapter differs from prompting.

Read from prediction records (``pipeline/predict.py``, or a reference model's in the same format):

- **Calibration**, from each row's ``label_probs`` (or ``probabilities``): the confidence is
  the probability of the predicted label. Expected calibration error over 10 equal width bins, Brier
  score over every label (the mean over rows of the summed squared error against the one hot gold),
  and selective accuracy at coverage 50, 80, 90 and 100%: accept the most confident rows up to that
  share and score only those. Rows with no distribution (a thinking baseline, whose label is parsed
  after sampled reasoning) have no confidence; those files report calibration as None.
- **Truncation and parse failures**: the share of rows whose request stopped at its token limit
  (``finish_reason`` ``length``) and the share with no label parsed.
- **Throughput**: rows over the whole pass's wall seconds (``<file>.pass.json``), per GPU, at the
  pass's concurrency. Per request latency stays in ``score.cost``.

``summary`` gathers them for one prediction file; ``score_file`` reads a file and its pass record.
"""

import json
from pathlib import Path

COVERAGES = (0.5, 0.8, 0.9, 1.0)
BINS = 10


def distribution(record):
    return record.get("label_probs") or record.get("probabilities")


def calibration(rows, records, labels):
    """ECE, Brier and selective accuracy over the rows whose record carries a label distribution."""
    gold = {r["id"]: r["label"] for r in rows}
    points = []
    for rec in records:
        dist = distribution(rec)
        if rec["id"] not in gold or not dist:
            continue
        pred = rec.get("prediction")
        conf = dist.get(pred, 0.0) if pred else 0.0
        brier = sum((dist.get(l, 0.0) - (1.0 if l == gold[rec["id"]] else 0.0)) ** 2 for l in labels)
        points.append((conf, pred == gold[rec["id"]], brier))
    if not points:
        return None
    n = len(points)
    ece = 0.0
    for b in range(BINS):
        lo, hi = b / BINS, (b + 1) / BINS
        inside = [p for p in points if lo < p[0] <= hi or (b == 0 and p[0] == 0)]
        if inside:
            conf = sum(p[0] for p in inside) / len(inside)
            acc = sum(p[1] for p in inside) / len(inside)
            ece += len(inside) / n * abs(conf - acc)
    ranked = sorted(points, key=lambda p: -p[0])
    selective = {}
    for c in COVERAGES:
        k = max(1, round(c * n))
        selective[f"{int(c * 100)}"] = round(100 * sum(p[1] for p in ranked[:k]) / k, 1)
    return {"rows": n, "ece": round(ece, 4), "brier": round(sum(p[2] for p in points) / n, 4),
            "mean_confidence": round(sum(p[0] for p in points) / n, 4),
            "selective_accuracy": selective}


def failures(rows, records, labels):
    """Shares of rows stopped at the token limit and with no label, over the test rows."""
    by = {rec["id"]: rec for rec in records}
    n = len(rows)
    length = sum(1 for r in rows if by.get(r["id"], {}).get("finish_reason") == "length")
    known = sum(1 for r in rows if by.get(r["id"], {}).get("finish_reason") is not None)
    unparsed = sum(1 for r in rows if by.get(r["id"], {}).get("prediction") not in labels)
    return {"rows": n, "stopped_at_limit_pct": round(100 * length / n, 2) if known else None,
            "unparsed_pct": round(100 * unparsed / n, 2)}


def throughput(pass_record):
    """Decisions per second per GPU over the whole pass."""
    if not pass_record or not pass_record.get("wall_seconds"):
        return None
    gpus = pass_record.get("gpus") or 1
    return {"decisions_per_second_per_gpu": round(pass_record["rows"] / pass_record["wall_seconds"] / gpus, 3),
            "wall_seconds": pass_record["wall_seconds"], "concurrency": pass_record.get("concurrency"),
            "engine": pass_record.get("engine")}


def summary(rows, records, labels, pass_record=None):
    records = records or []
    return {"calibration": calibration(rows, records, labels), "failures": failures(rows, records, labels),
            "throughput": throughput(pass_record)}


def score_file(rows, path, labels):
    """``summary`` for a prediction file, with its pass record when there is one."""
    from prompt2adapter.pipeline import runs

    path = Path(path)
    records = runs.read_jsonl(path)
    pass_path = path.with_suffix(".pass.json")
    pass_record = json.loads(pass_path.read_text()) if pass_path.exists() else None
    if pass_record is None and records and records[0].get("wall_seconds_total"):
        pass_record = {"wall_seconds": records[0]["wall_seconds_total"], "rows": len(records),
                       "concurrency": records[0].get("concurrency"), "gpus": 1}
    return summary(rows, records, labels, pass_record)


# ──────────────────────────────────────────────────────────────────────────
# Building an adapter: what it costs, and when it pays back
# ──────────────────────────────────────────────────────────────────────────

def _sacct_hours(job_ids):
    """GPU hours of SLURM jobs: elapsed time times allocated GPUs, from sacct."""
    import subprocess

    if not job_ids:
        return 0.0, []
    out = subprocess.run(["sacct", "-j", ",".join(str(j) for j in job_ids), "-n", "-X", "-P",
                          "-o", "JobID,JobName,ElapsedRaw,AllocTRES"], capture_output=True, text=True, timeout=60)
    total, jobs = 0.0, []
    for line in out.stdout.splitlines():
        jid, name, elapsed, tres = (line.split("|") + ["", "", "", ""])[:4]
        import re

        gpus = int(re.search(r"gres/gpu=(\d+)", tres).group(1)) if "gres/gpu=" in tres else 0
        hours = int(elapsed or 0) / 3600 * gpus
        total += hours
        jobs.append({"job_id": jid, "name": name, "gpu_hours": round(hours, 4)})
    return total, jobs


def build_cost(run, baseline="prompt_thinking", adapter=None, base=None, baseline_dir=None):
    """What a run spent building its adapters, and the decisions after which they pay back.

    - Teacher GPU hours: from ``timing.jsonl`` (each round's and dev's wall seconds while the
      teachers were held, times the number of teachers), which counts the time the teachers worked,
      not the idle time their jobs were held.
    - Training GPU hours: each kind's ``train/<task>/<base>/<kind>/job.json`` job, and any job ids
      listed in ``train_job_id`` files, from sacct.
    - Person rows: rows a person reviewed, labeled for the definition, or certified, from
      ``annotate/<task>/answers.json``.
    - Break even: build GPU seconds over the GPU seconds per decision saved, where a decision's
      GPU seconds are its latency divided by the pass's concurrency, adapter against ``baseline``
      on the rows both recorded. ``baseline_dir`` reads the baseline from another predictions
      directory, such as ``<run>/predictions/test/v2``, whose rows carry usage."""
    import json

    from prompt2adapter.pipeline import runs

    run = Path(run)
    timing = runs.read_jsonl(run / "timing.jsonl") if (run / "timing.jsonl").exists() else []
    teacher_hours = sum(t["seconds"] * t.get("teachers", 3) for t in timing) / 3600
    job_ids = set()
    for j in run.glob("train/*/*/*/job.json"):
        job_ids.add(json.loads(j.read_text())["job_id"])
    for f in run.glob("train*_job_id"):
        job_ids.add(f.read_text().strip())
    train_hours, train_jobs = _sacct_hours(sorted(job_ids))
    person = {}
    for task in ("review", "definition", "certify"):
        path = run / "annotate" / task / "answers.json"
        person[task] = len(json.loads(path.read_text())) if path.exists() else 0
    out = {"teacher_gpu_hours": round(teacher_hours, 3), "teacher_phases": len(timing),
           "teacher_timing_source": sorted({t.get("source", "loop") for t in timing}) or None,
           "train_gpu_hours": round(train_hours, 3), "train_jobs": train_jobs,
           "person_rows": person, "person_rows_total": sum(person.values())}
    preds = run / "predictions" / "test"
    if adapter and base and preds.exists():
        a = preds / f"{base}.{adapter}.jsonl"
        b = Path(baseline_dir or preds) / f"{base}.{baseline}.jsonl"
        if a.exists() and b.exists():
            per = {}
            for name, path in (("adapter", a), ("baseline", b)):
                recs = [r for r in runs.read_jsonl(path) if r.get("seconds") is not None]
                pass_path = path.with_suffix(".pass.json")
                conc = json.loads(pass_path.read_text()).get("concurrency") if pass_path.exists() else None
                if not recs:
                    per[name] = None
                    continue
                mean = sum(r["seconds"] for r in recs) / len(recs)
                per[name] = {"latency_seconds": round(mean, 4), "concurrency": conc,
                             "gpu_seconds_per_decision": round(mean / (conc or 1), 5),
                             "completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in recs) / len(recs), 1)}
            out["per_decision"] = per
            out["baseline_file"] = str(b)
            if per.get("adapter") and per.get("baseline"):
                saved = per["baseline"]["gpu_seconds_per_decision"] - per["adapter"]["gpu_seconds_per_decision"]
                build = (teacher_hours + train_hours) * 3600
                out["break_even_decisions"] = round(build / saved) if saved > 0 else None
                out["break_even_basis"] = ("build GPU seconds over GPU seconds saved per decision, "
                                           "latency divided by the pass's concurrency")
    return out


# ──────────────────────────────────────────────────────────────────────────
# The headline scores: accuracy, weighted F1, per class F1, macro F1;
# ROC AUC for civil_comments, from the label probabilities
# ──────────────────────────────────────────────────────────────────────────

def f1_scores(rows, preds, labels):
    """Per class F1, weighted F1 (by each class's count in the rows), and macro F1. A row with no
    prediction, or one that is not a label, is wrong, as in ``score``."""
    gold = [r["label"] for r in rows]
    pred = [preds.get(r["id"]) for r in rows]
    per = {}
    for l in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == l and p == l)
        fp = sum(1 for g, p in zip(gold, pred) if g != l and p == l)
        fn = sum(1 for g, p in zip(gold, pred) if g == l and p != l)
        support = tp + fn
        if not support and not fp:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        per[l] = {"f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                  "support": support}
    total = sum(v["support"] for v in per.values())
    weighted = sum(v["f1"] * v["support"] for v in per.values()) / total if total else 0.0
    present = [v["f1"] for v in per.values() if v["support"]]
    return {"weighted_f1": round(100 * weighted, 1), "macro_f1": round(100 * sum(present) / len(present), 1) if present else None,
            "per_class_f1": {l: round(100 * v["f1"], 1) for l, v in per.items()}}


def roc_auc(rows, records, positive):
    """ROC AUC of the probability of ``positive`` against the gold label, over rows with a
    distribution: the chance a random positive row scores above a random negative one (ties half)."""
    gold = {r["id"]: r["label"] == positive for r in rows}
    pts = [(distribution(rec).get(positive, 0.0), gold[rec["id"]]) for rec in records
           if rec["id"] in gold and distribution(rec)]
    pos = [s for s, g in pts if g]
    neg = [s for s, g in pts if not g]
    if not pos or not neg:
        return None
    ranked = sorted(pts, key=lambda p: p[0])
    # Mann Whitney: the sum of positive ranks, ties given their average rank.
    ranks, i = {}, 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    pos_ranks = sum(ranks[k] for k, (_, g) in enumerate(ranked) if g)
    auc = (pos_ranks - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    return round(100 * auc, 1)


# The task specific addition: civil_comments reports ROC AUC of the toxic label.
AUC_POSITIVE = {"civil_comments": "toxic"}
