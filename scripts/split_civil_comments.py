#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the test/dev/seed split of Civil Comments toxicity, deterministically.

Reads Civil Comments (google/civil_comments, CC0, the Jigsaw Unintended Bias in Toxicity
Classification release) at a pinned revision, and writes:

    <out-dir>/test.ids.jsonl, dev.ids.jsonl, seed.ids.jsonl   one row per comment: id, label, provenance
    <out-dir>/manifest.json                       arguments, source checksums, counts

The rows hold ids, labels and the toxicity score only, not comment text; `--full-out DIR` also
writes full rows (text, label) for every split into DIR.

Method, in short (docs/data/civil_comments.md has the reasons):

1. A comment is `toxic` when its toxicity score, the fraction of raters who called it toxic or
   very toxic, is at least `--threshold` (0.5, the usual threshold), and `civil` otherwise.
2. Test is drawn from the dataset's own test split (97,320 comments, 8.0% toxic), balanced:
   `--test-per-label` of each label, so toxic recall rests on as many rows as civil recall.
   Comments longer than `--max-chars` are left out, so a row fits a prompt and a page.
3. Dev is drawn the same way from the train split, after dropping any train comment whose
   normalized text equals a test comment's.
4. Seeds are drawn from dev only, a fixed number per label, from comments with a clear
   majority (toxicity at least 0.7, or at most 0.1), so the examples a person starts from are
   not borderline.

Ids are `civil_comments:<split>:<row index in the source split>`, so a row can be found again in
the source.
"""

import argparse
import collections
import hashlib
import json
import os
import random
import re

SPLIT_VERSION = "1"
REPO = "google/civil_comments"
REVISION = "f2970eb3a55777454c94069077cc8d9b5866312d"
FILES = {"test": ["data/test-00000-of-00001.parquet"],
         "train": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]}


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(split, threshold, max_chars):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    paths, rows, i = [], [], 0
    for name in FILES[split]:
        path = hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION)
        paths.append(path)
        table = pq.read_table(path, columns=["text", "toxicity"]).to_pydict()
        for text, tox in zip(table["text"], table["toxicity"]):
            if text and text.strip() and len(text) <= max_chars:
                rows.append({"id": f"civil_comments:{split}:{i}", "source_split": split, "source_row": i,
                             "text": text, "toxicity": round(float(tox), 4),
                             "label": "toxic" if tox >= threshold else "civil"})
            i += 1
    return paths, rows, i


def balanced(rows, k, rng, keep=lambda r: True):
    by = collections.defaultdict(list)
    for r in rows:
        if keep(r):
            by[r["label"]].append(r)
    out = []
    for label in sorted(by):
        pool = sorted(by[label], key=lambda r: r["source_row"])
        rng.shuffle(pool)
        out += pool[:k]
    return sorted(out, key=lambda r: r["id"])


def write_jsonl(path, rows, fields=None):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in fields} if fields else r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--full-out", help="also write full rows with the comment text here")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-chars", type=int, default=1000)
    ap.add_argument("--test-per-label", type=int, default=200)
    ap.add_argument("--dev-per-label", type=int, default=200)
    ap.add_argument("--seeds-per-label", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    test_paths, test_pool, test_total = load("test", args.threshold, args.max_chars)
    train_paths, train_pool, train_total = load("train", args.threshold, args.max_chars)

    test = balanced(test_pool, args.test_per_label, rng)
    test_texts = {norm(r["text"]) for r in test_pool}
    clean_train = [r for r in train_pool if norm(r["text"]) not in test_texts]
    dev = balanced(clean_train, args.dev_per_label, rng)
    clear = lambda r: r["toxicity"] >= 0.7 or r["toxicity"] <= 0.1
    seeds = balanced(dev, args.seeds_per_label, rng, keep=clear)

    assert not {norm(r["text"]) for r in test} & {norm(r["text"]) for r in dev}
    assert {r["id"] for r in seeds} <= {r["id"] for r in dev}

    def share(rows):
        return round(sum(r["label"] == "toxic" for r in rows) / len(rows), 4)

    fields = ["id", "source_split", "source_row", "toxicity", "label"]
    os.makedirs(args.out_dir, exist_ok=True)
    for name, part in (("test", test), ("dev", dev), ("seed", seeds)):
        write_jsonl(os.path.join(args.out_dir, f"{name}.ids.jsonl"), part, fields)
    manifest = {
        "split_version": SPLIT_VERSION,
        "arguments": {k: v for k, v in vars(args).items() if k not in ("out_dir", "full_out")},
        "source": {"repo": REPO, "revision": REVISION, "license": "cc0-1.0",
                   "sha256": {os.path.basename(p): sha256_file(p) for p in test_paths + train_paths}},
        "source_counts": {"test": {"rows": test_total, "kept_by_length": len(test_pool), "toxic_share": share(test_pool)},
                          "train": {"rows": train_total, "kept_by_length": len(train_pool), "toxic_share": share(train_pool)}},
        "counts": {name: {"rows": len(part), "labels": dict(sorted(collections.Counter(r["label"] for r in part).items()))}
                   for name, part in (("test", test), ("dev", dev), ("seed", seeds))},
        "train_dropped_as_test_duplicates": len(train_pool) - len(clean_train),
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    if args.full_out:
        os.makedirs(args.full_out, exist_ok=True)
        for name, part in (("test", test), ("dev", dev), ("seed", seeds)):
            write_jsonl(os.path.join(args.full_out, f"{name}.jsonl"), part, ["id", "text", "label", "toxicity"])
    print(json.dumps({k: v for k, v in manifest["counts"].items()}))


if __name__ == "__main__":
    main()
