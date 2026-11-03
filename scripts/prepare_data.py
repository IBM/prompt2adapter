#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare the example tasks' data in one step: the text the demo reads, and the test files to upload.

    env/bin/python scripts/prepare_data.py                     # both tasks
    env/bin/python scripts/prepare_data.py --tasks civil_comments --sample 100

For each task it writes ``data/<task>/full/`` (the recorded split's rows with their text, which the
demo reads) and ``demo/test_sets/<task>_test.jsonl`` and ``.csv`` (the recorded test, ready to upload
in Evaluate). Both are outside git.

- civil_comments: downloads Civil Comments from Hugging Face at a pinned revision and rebuilds the
  split (``split_civil_comments.py``), checking that it reproduces the recorded ids.
- answerability: downloads MTRAG's Reference + RAG human task file at a pinned commit (5 MB), checks
  its SHA-256 against the manifest, rebuilds the split (``split_mtrag_answerability.py``) and checks
  that it reproduces the recorded ids.

``--sample N`` also writes an N row sample of each test, drawn per label in proportion, for a quick
run on a Mac. Run it again at any time; it rewrites the same files.
"""

import argparse
import filecmp
import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TASKS = ("civil_comments", "answerability")
MTRAG_DIR = ROOT / "data" / "mtrag_answerability_v3"
MTRAG_URL = "https://raw.githubusercontent.com/IBM/mt-rag-benchmark/{commit}/{path}"


def run(args):
    print("+ " + " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], check=True)


def civil_comments():
    """Rebuild the split into a scratch directory, check its ids match the recorded ones, and keep the text."""
    recorded = ROOT / "data" / "civil_comments"
    with tempfile.TemporaryDirectory() as tmp:
        run([sys.executable, SCRIPTS / "split_civil_comments.py", "--out-dir", tmp, "--full-out", recorded / "full"])
        for name in ("test", "dev", "seed"):
            if not filecmp.cmp(Path(tmp) / f"{name}.ids.jsonl", recorded / f"{name}.ids.jsonl", shallow=False):
                sys.exit(f"civil_comments: the rebuilt {name} split differs from data/civil_comments/{name}.ids.jsonl")
    print("civil_comments: text written to data/civil_comments/full, matching the recorded split")


def answerability():
    """Download the pinned MTRAG file, check it, rebuild the split from it, check that the rebuild
    gives the recorded ids, and keep the text."""
    manifest = json.loads((MTRAG_DIR / "manifest.json").read_text())
    commit, sums, args = manifest["mtrag_commit"], manifest["source_sha256"], manifest["arguments"]
    with tempfile.TemporaryDirectory() as tmp:
        for path in sums:
            dest = Path(tmp) / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = MTRAG_URL.format(commit=commit, path=path)
            print(f"+ download {url}", flush=True)
            urllib.request.urlretrieve(url, dest)
            got = hashlib.sha256(dest.read_bytes()).hexdigest()
            if got != sums[path]:
                sys.exit(f"answerability: {path} has SHA-256 {got}, not the manifest's {sums[path]}")
        out = Path(tmp) / "rebuilt"
        run([sys.executable, "-I", SCRIPTS / "split_mtrag_answerability.py", "--mtrag-dir", tmp,
             "--sources", args["sources"], "--setting", manifest["setting"], "--dev", args["dev"],
             "--test-frac", str(args["test_frac"]), "--seed", str(args["seed"]), "--seed-plan", args["seed_plan"],
             "--exclude-domains", ",".join(args["exclude_domains"]), "--out-dir", out, "--full-out", MTRAG_DIR / "full"])
        for name in ("test", "dev", "seed"):
            if not filecmp.cmp(out / f"{name}.ids.jsonl", MTRAG_DIR / f"{name}.ids.jsonl", shallow=False):
                sys.exit(f"answerability: the rebuilt {name} split differs from {MTRAG_DIR.relative_to(ROOT)}/{name}.ids.jsonl")
    print(f"answerability: text written to {MTRAG_DIR.relative_to(ROOT)}/full, matching the recorded split")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS), choices=TASKS)
    ap.add_argument("--sample", type=int, help="also write an N row sample of each test, for a quick run")
    a = ap.parse_args()
    for task in a.tasks:
        {"civil_comments": civil_comments, "answerability": answerability}[task]()
    export = [sys.executable, SCRIPTS / "export_test_sets.py", "--tasks", *a.tasks]
    run(export + (["--sample", str(a.sample)] if a.sample else []))


if __name__ == "__main__":
    main()
