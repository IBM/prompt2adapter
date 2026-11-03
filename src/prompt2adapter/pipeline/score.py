# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""score predictions on test, the prompted baseline and every adapter with one scorer.

Accuracy and weighted F1 are the headline, as the Granite model cards report them; F1 per label and
macro F1 sit beside them. Each has a 95% interval by bootstrap over groups (conversations or
queries; a row's ``group`` field, else its id), since rows within a group are correlated. Balanced
accuracy and recall per label are computed too.
A paired comparison against the baseline reports the difference with its own bootstrap interval
and an exact McNemar p.

Predictions are JSONL of {id, prediction}. A test row the predictions miss, or a prediction that is
not a label, counts as wrong, so a failed run reads as a low score rather than a high one. Where a
prediction also carries prompt_tokens, completion_tokens and seconds, ``cost`` summarizes what one
decision takes, and ``paired_cost`` compares two systems on the rows both recorded.
"""

import collections
import math
import random


def _metrics(rows, preds, labels):
    recall = {l: [0, 0] for l in labels}
    predicted = collections.Counter()
    correct = 0
    for r in rows:
        ok = preds.get(r["id"]) == r["label"]
        correct += ok
        recall[r["label"]][0] += ok
        recall[r["label"]][1] += 1
        if preds.get(r["id"]) in recall:
            predicted[preds[r["id"]]] += 1
    present = {l: c / n for l, (c, n) in recall.items() if n}
    # F1 per label, over the labels the test rows have; weighted F1 weighs each by its support, as
    # sklearn's average="weighted" does; macro F1 weighs them equally.
    f1 = {}
    for l, (tp, support) in recall.items():
        if not support:
            continue
        precision = tp / predicted[l] if predicted[l] else 0.0
        rec = tp / support
        f1[l] = 2 * precision * rec / (precision + rec) if precision + rec else 0.0
    total = sum(n for _, n in recall.values())
    return {"accuracy": correct / len(rows), "balanced_accuracy": sum(present.values()) / len(present),
            "weighted_f1": sum(f1[l] * recall[l][1] for l in f1) / total, "macro_f1": sum(f1.values()) / len(f1),
            "recall": present, "f1": f1}


def _groups(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r.get("group") or r["id"]].append(r)
    return list(by.values())


def score(rows, preds, labels, n_boot=2000, seed=0):
    point = _metrics(rows, preds, labels)
    groups = _groups(rows)
    rng = random.Random(seed)
    draws = collections.defaultdict(list)
    for _ in range(n_boot):
        sample = [r for g in (rng.choice(groups) for _ in groups) for r in g]
        m = _metrics(sample, preds, labels)
        for k in ("accuracy", "weighted_f1", "macro_f1", "balanced_accuracy"):
            draws[k].append(m[k])
        for l, v in m["f1"].items():
            draws[f"f1:{l}"].append(v)

    def ci(xs):
        xs = sorted(xs)
        return [xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]]

    unparsed = sum(1 for r in rows if preds.get(r["id"]) not in labels)
    return {"n": len(rows), "groups": len(groups),
            **{k: round(100 * v, 1) for k, v in point.items() if k not in ("recall", "f1")},
            "recall": {l: round(100 * v, 1) for l, v in point["recall"].items()},
            "f1": {l: round(100 * v, 1) for l, v in point["f1"].items()},
            "ci95": {k: [round(100 * x, 1) for x in ci(v)] for k, v in draws.items()},
            "unparsed": unparsed}


PAIRED = ("accuracy", "weighted_f1", "macro_f1", "balanced_accuracy")


def mcnemar_p(b, c):
    """Exact two-sided McNemar p, b and c the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(rows, preds_a, preds_b, labels, n_boot=2000, seed=0):
    """``a`` against ``b`` (the baseline): difference in accuracy, weighted F1, macro F1 and balanced
    accuracy, with intervals."""
    groups = _groups(rows)
    rng = random.Random(seed)
    diffs = collections.defaultdict(list)
    for _ in range(n_boot):
        sample = [r for g in (rng.choice(groups) for _ in groups) for r in g]
        ma, mb = _metrics(sample, preds_a, labels), _metrics(sample, preds_b, labels)
        for k in PAIRED:
            diffs[k].append(ma[k] - mb[k])
        for l in labels:
            if l in ma["f1"] and l in mb["f1"]:
                diffs[f"f1:{l}"].append(ma["f1"][l] - mb["f1"][l])
    ma, mb = _metrics(rows, preds_a, labels), _metrics(rows, preds_b, labels)
    a_only = sum(preds_a.get(r["id"]) == r["label"] != preds_b.get(r["id"]) for r in rows)
    b_only = sum(preds_b.get(r["id"]) == r["label"] != preds_a.get(r["id"]) for r in rows)
    out = {}
    for k in PAIRED:
        xs = sorted(diffs[k])
        out[k] = {"diff": round(100 * (ma[k] - mb[k]), 1),
                  "ci95": [round(100 * xs[int(0.025 * len(xs))], 1), round(100 * xs[int(0.975 * len(xs)) - 1], 1)]}
    for l in labels:
        xs = sorted(diffs.get(f"f1:{l}", []))
        if xs:
            out[f"f1:{l}"] = {"diff": round(100 * (ma["f1"][l] - mb["f1"][l]), 1),
                              "ci95": [round(100 * xs[int(0.025 * len(xs))], 1), round(100 * xs[int(0.975 * len(xs)) - 1], 1)]}
    out["mcnemar"] = {"a_right_b_wrong": a_only, "b_right_a_wrong": b_only, "p": round(mcnemar_p(a_only, b_only), 4)}
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    mid = len(xs) // 2
    return round(xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2, 4)


def cost(usage):
    """Mean and median tokens and seconds per decision over prediction records (or usage dicts)."""
    usage = [u for u in usage if u and u.get("completion_tokens") is not None]
    if not usage:
        return {}
    return {"cost": {"rows": len(usage),
                     "prompt_tokens_mean": _mean(u["prompt_tokens"] for u in usage),
                     "completion_tokens_mean": _mean(u["completion_tokens"] for u in usage),
                     "completion_tokens_median": _median(u["completion_tokens"] for u in usage),
                     "seconds_mean": _mean(u.get("seconds") for u in usage),
                     "seconds_median": _median(u.get("seconds") for u in usage),
                     "seconds_source": sorted({u.get("seconds_source") for u in usage if u.get("seconds_source")})}}


def paired_cost(usage_a, usage_b):
    """``a`` against ``b`` on the rows both recorded: the ratio of mean completion tokens and of mean
    seconds per decision, a below 1 meaning ``a`` is cheaper."""
    both = [i for i in usage_a if i in usage_b and usage_a[i].get("completion_tokens") is not None
            and usage_b[i].get("completion_tokens") is not None]
    if not both:
        return None
    out = {"rows": len(both)}
    for key in ("completion_tokens", "seconds"):
        a = _mean(usage_a[i].get(key) for i in both)
        b = _mean(usage_b[i].get(key) for i in both)
        out[f"{key}_a"], out[f"{key}_b"] = a, b
        out[f"{key}_ratio"] = round(a / b, 4) if a is not None and b else None
    return out
