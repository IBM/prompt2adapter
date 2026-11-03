# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""filter generated rows, each filter its own step with a count, then report balance.

Filters, in order:

1. ``no_majority``: the teachers' votes tie or none parsed, so the row has no label.
2. ``exact_duplicate``: the same rendered input as an earlier row.
3. ``near_duplicate``: cosine similarity of word and character n-gram TF-IDF vectors at or above
   ``near``, against any earlier kept row.
4. ``close_to_test``: similarity at or above ``test_near`` to any test row, a stricter threshold
   than near duplicates (Components, Filters). Also against dev, so dev keeps steering honestly.

The plan names embeddings for near duplicates; TF-IDF is used here because it needs no model, and
the threshold is checked on the run's own rows in the report. A row that disagrees with itself is
not dropped here: disagreement marks a row for a person rather than removing it.

``filter_run`` filters a run's joined rows and writes ``filtered.jsonl`` and ``filtered/``; the
annotate stage's ``page`` phase calls it.
"""

import collections
import re

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render, runs

NEAR = 0.90
TEST_NEAR = 0.80


def _norm(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def _vectorizer():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)),
    ])


def _normalize_rows(m):
    from sklearn.preprocessing import normalize

    return normalize(m)


def run_filters(c, rows, test_rows, dev_rows, near=NEAR, test_near=TEST_NEAR):
    """Return (kept, dropped, counts); dropped rows carry ``dropped_by``."""
    counts = collections.Counter()
    kept, dropped = [], []

    stage = []
    for r in rows:
        if r.get("label") is None:
            dropped.append({**r, "dropped_by": "no_majority"})
            counts["no_majority"] += 1
        else:
            stage.append(r)

    seen, stage2 = set(), []
    for r in stage:
        key = _norm(render.render(c, r))
        if key in seen:
            dropped.append({**r, "dropped_by": "exact_duplicate"})
            counts["exact_duplicate"] += 1
        else:
            seen.add(key)
            stage2.append(r)

    if not stage2:
        return kept, dropped, counts
    texts = [render.render(c, r) for r in stage2]
    held = [render.render(c, r) for r in test_rows + dev_rows]
    vec = _vectorizer().fit(texts + held)
    g = _normalize_rows(vec.transform(texts))
    h = _normalize_rows(vec.transform(held)) if held else None

    import numpy as np

    test_max = (g @ h.T).max(axis=1).toarray().ravel() if h is not None else np.zeros(len(texts))
    sims = (g @ g.T).toarray()
    kept_mask = np.zeros(len(texts), dtype=bool)
    for i, r in enumerate(stage2):
        if test_max[i] >= test_near:
            dropped.append({**r, "dropped_by": "close_to_test", "similarity": round(float(test_max[i]), 3)})
            counts["close_to_test"] += 1
            continue
        nearest = float(sims[i][kept_mask].max()) if kept_mask.any() else 0.0
        if nearest >= near:
            dropped.append({**r, "dropped_by": "near_duplicate", "similarity": round(float(nearest), 3)})
            counts["near_duplicate"] += 1
            continue
        kept_mask[i] = True
        kept.append(r)
    return kept, dropped, counts


def balance(c, rows):
    """Label balance and length spread, reported before training."""
    labels = collections.Counter(r["label"] for r in rows)
    lengths = sorted(len(render.render(c, r)) for r in rows) or [0]
    q = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))]
    return {"rows": len(rows), "labels": dict(sorted(labels.items())),
            "chars": {"p10": q(0.1), "p50": q(0.5), "p90": q(0.9), "max": lengths[-1]},
            "by_writer": dict(collections.Counter(r.get("writer") for r in rows)),
            "unanimous": sum(bool(r.get("unanimous")) for r in rows)}


def filter_run(run, near=NEAR, test_near=TEST_NEAR):
    """Filter a run's joined rows; returns the report written to ``filtered/report.json``."""
    c = contract_mod.load(run / "contract.yaml")
    rows = runs.read_jsonl(run / "generated.jsonl")
    test = runs.read_jsonl(run / "splits" / "test.jsonl")
    dev = runs.read_jsonl(run / "splits" / "dev.jsonl") if (run / "splits" / "dev.jsonl").exists() else []
    kept, dropped, counts = run_filters(c, rows, test, dev, near=near, test_near=test_near)
    runs.write_jsonl(run / "filtered.jsonl", kept)
    runs.write_jsonl(run / "filtered" / "dropped.jsonl", dropped)
    report = {"generated": len(rows), "removed": dict(counts), "kept": balance(c, kept),
              "thresholds": {"near": near, "test_near": test_near}}
    runs.write_json(run / "filtered" / "report.json", report)
    return report
