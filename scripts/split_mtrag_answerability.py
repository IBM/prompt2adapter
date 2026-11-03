#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the test, dev and seed split of MTRAG answerability, deterministically.

Reads the MTRAG human tasks (and, for version 1, the MTRAG-UN tasks) from a checkout of
https://github.com/IBM/mt-rag-benchmark and writes:

    <out-dir>/test.ids.jsonl, dev.ids.jsonl, seed.ids.jsonl   one row per task: ids, labels, provenance
    <out-dir>/manifest.json                       arguments, source checksums, counts

The rows hold ids and metadata only, not conversation or document text; ``--full-out DIR`` also
writes full rows (conversation, documents, label) for every split into DIR, for use as inputs.

The source checkout is data, not code: this script only reads its files. Run it with
``python3 -I`` so nothing in the working directory is imported.

Method, in short (docs/data/mtrag_answerability.md has the reasons):

1. Read the MTRAG human tasks. With ``--setting reference+rag`` (version 3, the recorded split), the
   tasks and passages are MTRAG's Reference + RAG file: retrieval's top 5 passages with the reference
   passages kept among them, so every task has the same kind of passages whatever its label. With
   ``--setting reference`` (versions 1 and 2), answerable tasks have their reference passages and
   unanswerable ones the Full RAG top 5.
2. Group conversations that share any user turn of 25 or more normalized characters, so a
   conversation and its near copy never land in different splits.
3. A group is test eligible when every member's last user turn is human written, no member is in a
   domain of ``--exclude-domains``, and, with ``--exclude-train-dir``, no member shares a user turn or
   a document with the conversations in that directory.
4. Seeds are chosen first, one per conversation group, then every other eligible group goes to test;
   dev is the seeds alone, and every remaining row is left out.

The recorded split in data/mtrag_answerability_v3 uses only the public MTRAG file: no domain and no
training data are excluded. To rebuild it, or write its text (``--full-out``):

    python3 -I scripts/split_mtrag_answerability.py --mtrag-dir MTRAG --sources mtrag-human \
        --setting reference+rag --dev seeds --test-frac 1 --exclude-domains "" \
        --out-dir OUT --full-out data/mtrag_answerability_v3/full
"""

import argparse
import collections
import glob
import gzip
import hashlib
import json
import os
import random
import re
import sys

SPLIT_VERSION = "1"
MIN_TURN_CHARS = 25
DOC_PREFIX_CHARS = 300

DOMAIN_FROM_COLLECTION = {
    "mt-rag-clapnq-elser-512-100-20240503": "clapnq",
    "mt-rag-fiqa-beir-elser-512-100-20240501": "fiqa",
    "mt-rag-govt-elser-512-100-20240611": "govt",
    "mt-rag-ibmcloud-elser-512-100-20240502": "ibmcloud",
    "clapnq": "clapnq", "fiqa": "fiqa", "govt": "govt", "ibmcloud": "ibmcloud",
}
BINARY = {"ANSWERABLE": "answerable", "UNANSWERABLE": "unanswerable"}
# Seeds per source label. Only the two labels the first, binary task scores; PARTIAL, UNDERSPECIFIED
# and CONVERSATIONAL wait until the task contract says what they map to.
DEFAULT_SEED_PLAN = "ANSWERABLE=8,UNANSWERABLE=8"

SOURCES = {
    "mtrag-human": "mtrag-human/generation_tasks/reference.jsonl",
    "mtrag-human-rag": "mtrag-human/generation_tasks/RAG.jsonl",
    "mtragun-human": "mtragun-human/generation_tasks/reference.jsonl",
}
# MTRAG's Reference + RAG setting: retrieval's top 5 passages with the reference passages kept among
# them, for the 436 human tasks with 2 or fewer references. Every task, answerable or not, has the
# same kind of 5 passages, and an answerable task's answer is always among them.
REFERENCE_RAG = "mtrag-human/generation_tasks/reference+RAG.jsonl"
# Domains kept out of test (their rows can still be seeds). Versions 1 and 2 kept out Govt; version 3
# keeps out none. Set from --exclude-domains.
EXCLUDED_DOMAINS = {"govt"}


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_git_head(repo):
    """The checkout's commit, read as text from .git; None if it cannot be found."""
    head_path = os.path.join(repo, ".git", "HEAD")
    if not os.path.isfile(head_path):
        return None
    head = open(head_path).read().strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    ref_path = os.path.join(repo, ".git", ref)
    if os.path.isfile(ref_path):
        return open(ref_path).read().strip()
    packed = os.path.join(repo, ".git", "packed-refs")
    if os.path.isfile(packed):
        for line in open(packed):
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    return None


def load_train(train_dir):
    """User turns and document prefixes in a directory of training conversations (gzipped JSONL of
    ``{"messages": [...]}``)."""
    files = sorted(glob.glob(os.path.join(train_dir, "*.jsonl.gz")))
    if not files:
        sys.exit(f"no *.jsonl.gz under {train_dir}")
    turns, docs, checksums = set(), set(), {}
    for path in files:
        checksums[os.path.basename(path)] = sha256_file(path)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                for m in json.loads(line)["messages"]:
                    if m["role"] == "user":
                        turns.add(norm(m["content"]))
                    elif m["role"] == "documents":
                        for d in m["content"]:
                            docs.add(norm(d)[:DOC_PREFIX_CHARS])
    return turns, docs, checksums


def user_turns(task):
    return [norm(t["text"]) for t in task["input"] if t["speaker"] == "user"]


def build_reference_rag_rows(mtrag_dir, train_turns, train_docs):
    """Rows from MTRAG's Reference + RAG file: each task's passages are its own 5, for either label."""
    tasks = read_jsonl(os.path.join(mtrag_dir, REFERENCE_RAG))
    rows = []
    for line_no, t in enumerate(tasks, start=1):
        source_label = (t.get("Answerability") or t.get("answerability"))[0]
        turns = user_turns(t)
        long_turns = [u for u in turns if len(u) >= MIN_TURN_CHARS]
        docs = [norm(c["text"])[:DOC_PREFIX_CHARS] for c in t["contexts"]]
        overlap = []
        if any(u in train_turns for u in long_turns):
            overlap.append("user_turn")
        if any(d in train_docs for d in docs):
            overlap.append("document")
        rows.append({
            "id": f"mtrag:{t['task_id']}", "source": "mtrag-human", "source_file": REFERENCE_RAG,
            "source_line": line_no, "task_id": t["task_id"], "conversation_id": t["conversation_id"],
            "turn": int(t["turn"]), "domain": DOMAIN_FROM_COLLECTION[t["Collection"]],
            "source_label": source_label, "label": BINARY.get(source_label),
            "question_type": t.get("Question Type"), "multi_turn": t.get("Multi-Turn"),
            "last_turn_author": t["input"][-1]["metadata"].get("author_type"),
            "n_reference_contexts": None, "documents": "reference+rag", "rag_top5_has_reference": "all",
            "excluded_train_overlap": overlap,
            "last_user_sha1": hashlib.sha1(turns[-1].encode()).hexdigest()[:12], "_turns": long_turns,
        })
    return rows, tasks


def build_rows(mtrag_dir, train_turns, train_docs):
    human = read_jsonl(os.path.join(mtrag_dir, SOURCES["mtrag-human"]))
    human_rag = {r["task_id"]: r for r in read_jsonl(os.path.join(mtrag_dir, SOURCES["mtrag-human-rag"]))}
    # MTRAG-UN is read only when it is there; the answerability split uses the human tasks alone.
    un_path = os.path.join(mtrag_dir, SOURCES["mtragun-human"])
    un = read_jsonl(un_path) if os.path.isfile(un_path) else []

    rows = []
    for source, tasks in (("mtrag-human", human), ("mtragun-human", un)):
        prefix = "mtrag" if source == "mtrag-human" else "mtragun"
        for line_no, t in enumerate(tasks, start=1):
            label_field = t.get("Answerability") or t.get("answerability")
            if not label_field or len(label_field) != 1:
                sys.exit(f"{source} line {line_no}: expected one answerability label, got {label_field}")
            source_label = label_field[0]
            domain = DOMAIN_FROM_COLLECTION[t["Collection"]]
            turns = user_turns(t)
            long_turns = [u for u in turns if len(u) >= MIN_TURN_CHARS]
            ref_docs = [norm(c["text"])[:DOC_PREFIX_CHARS] for c in t["contexts"]]
            overlap = []
            if any(u in train_turns for u in long_turns):
                overlap.append("user_turn")
            if any(d in train_docs for d in ref_docs):
                overlap.append("reference_document")
            # Where an input's documents come from. Unanswerable tasks have no reference passages;
            # MTRAG human gives retrieved top 5 passages for them in RAG.jsonl, MTRAG-UN gives none.
            if t["contexts"]:
                documents = "reference"
            elif source == "mtrag-human" and source_label == "UNANSWERABLE":
                documents = "rag_top5"
                rag_docs = [norm(c["text"])[:DOC_PREFIX_CHARS] for c in human_rag[t["task_id"]]["contexts"]]
                if any(d in train_docs for d in rag_docs) and "rag_document" not in overlap:
                    overlap.append("rag_document")
            else:
                documents = "none_in_source"
            # Whether the MTRAG human Full RAG setting's top 5 passages hold every reference passage,
            # so the task keeps its label when it is posed with retrieved rather than reference documents.
            rag_has_reference = None
            if source == "mtrag-human" and t["contexts"]:
                ref_ids = {c["document_id"] for c in t["contexts"]}
                rag_ids = {c["document_id"] for c in human_rag[t["task_id"]]["contexts"]}
                rag_has_reference = "all" if ref_ids <= rag_ids else ("some" if ref_ids & rag_ids else "none")
            rows.append({
                "id": f"{prefix}:{t['task_id']}",
                "source": source,
                "source_file": SOURCES[source],
                "source_line": line_no,
                "task_id": t["task_id"],
                "conversation_id": t["conversation_id"],
                "turn": int(t["turn"]),
                "domain": domain,
                "source_label": source_label,
                "label": BINARY.get(source_label),
                "question_type": t.get("Question Type"),
                "multi_turn": t.get("Multi-Turn"),
                "last_turn_author": t["input"][-1]["metadata"].get("author_type"),
                "n_reference_contexts": len(t["contexts"]),
                "documents": documents,
                "rag_top5_has_reference": rag_has_reference,
                "excluded_train_overlap": overlap,
                "last_user_sha1": hashlib.sha1(turns[-1].encode()).hexdigest()[:12],
                "_turns": long_turns,
            })
    return rows, human, human_rag, un


def group_conversations(rows):
    """Union conversations that share a long user turn; returns {conversation key: group id}."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    for r in rows:
        key = (r["source"], r["conversation_id"])
        find(key)
        for u in r["_turns"]:
            if u in owner:
                parent[find(key)] = find(owner[u])
            else:
                owner[u] = key
    members = collections.defaultdict(list)
    for key in parent:
        members[find(key)].append(key)
    group_of = {}
    for root, keys in members.items():
        # A stable id independent of iteration order: the smallest member key.
        src, cid = min(keys)
        gid = f"g:{'mtrag' if src == 'mtrag-human' else 'mtragun'}:{cid}"
        for k in keys:
            group_of[k] = gid
    return group_of


def mark_eligibility(rows):
    by_group = collections.defaultdict(list)
    for r in rows:
        by_group[r["group_id"]].append(r)
    for gid, members in by_group.items():
        reasons = set()
        if any(r["domain"] in EXCLUDED_DOMAINS for r in members):
            reasons.add("excluded_domain")
        if any(r["excluded_train_overlap"] for r in members):
            reasons.add("excluded_train_overlap")
        if any(r["last_turn_author"] != "human" for r in members):
            reasons.add("model_written_last_turn")
        for r in members:
            r["test_ineligible"] = sorted(reasons)


def assign_splits(rows, test_frac, seed, reserved=()):
    """Assign eligible groups to test or dev. Groups in ``reserved`` (version 2's seed groups) and
    ineligible groups go to dev."""
    by_group = collections.defaultdict(list)
    for r in rows:
        by_group[r["group_id"]].append(r)

    eligible, ineligible = [], []
    for gid in sorted(by_group):
        members = by_group[gid]
        reasons = set()
        if any(r["domain"] in EXCLUDED_DOMAINS for r in members):
            reasons.add("excluded_domain")
        if any(r["excluded_train_overlap"] for r in members):
            reasons.add("excluded_train_overlap")
        if any(r["last_turn_author"] != "human" for r in members):
            reasons.add("model_written_last_turn")
        for r in members:
            r["test_ineligible"] = sorted(reasons)
        (ineligible if reasons or gid in reserved else eligible).append(gid)

    stratum = lambda r: (r["source"], r["domain"], r["source_label"])
    total = collections.Counter(stratum(r) for g in eligible for r in by_group[g])
    in_test = collections.Counter()
    in_dev = collections.Counter()

    def cost(test_counts, dev_counts):
        # How far each stratum's test share is from test_frac, over what has been assigned so far.
        return sum(((test_counts[k] - test_frac * (test_counts[k] + dev_counts[k])) / total[k]) ** 2
                   for k in total)

    rng = random.Random(seed)
    order = list(eligible)
    rng.shuffle(order)
    # Large groups first, so the small ones can even out the strata at the end.
    order.sort(key=lambda g: -len(by_group[g]))
    for gid in order:
        add = collections.Counter(stratum(r) for r in by_group[gid])
        to_test = cost(in_test + add, in_dev)
        to_dev = cost(in_test, in_dev + add)
        if to_test < to_dev or (to_test == to_dev and rng.random() < test_frac):
            split = "test"
            in_test += add
        else:
            split = "dev"
            in_dev += add
        for r in by_group[gid]:
            r["split"] = split
    for gid in ineligible:
        for r in by_group[gid]:
            r["split"] = "dev"


def parse_seed_plan(text):
    plan = {}
    for part in text.split(","):
        label, n = part.split("=")
        plan[label.strip()] = int(n)
    return plan


def choose_seeds_first(rows, plan, seed):
    """Version 2's seeds, chosen before test: one per conversation group, clean of the excluded
    training data, human written, documents available, spread over domains round robin. Groups
    test cannot take are used first; then, for unanswerable seeds, eligible groups holding a single
    unanswerable row, and for answerable seeds, eligible groups holding none, smallest first, so the
    seeds cost test as few unanswerable rows as possible. Marks each seed's whole group as used."""
    by_group = collections.defaultdict(list)
    for r in rows:
        by_group[r["group_id"]].append(r)
    unans_in = {g: sum(1 for r in m if r["source_label"] == "UNANSWERABLE") for g, m in by_group.items()}
    ineligible = {g for g, m in by_group.items() if m[0]["test_ineligible"]}
    rng = random.Random(seed + 1)
    used, seeds = set(), []
    for label in sorted(plan):
        pool = [r for r in rows if r["source_label"] == label and not r["excluded_train_overlap"]
                and r["last_turn_author"] == "human" and r["documents"] != "none_in_source"]
        pool.sort(key=lambda r: r["id"])
        rng.shuffle(pool)

        def tier(r):
            g = r["group_id"]
            if g in ineligible:
                return 0
            fits = unans_in[g] == 1 if label == "UNANSWERABLE" else unans_in[g] == 0
            return 1 if fits else 2

        picked = []
        for t in (0, 1, 2):
            candidates = sorted((r for r in pool if tier(r) == t), key=lambda r: len(by_group[r["group_id"]]) if t else 0)
            by_domain = collections.defaultdict(list)
            for r in candidates:
                by_domain[r["domain"]].append(r)
            domains, i = sorted(by_domain), 0
            while len(picked) < plan[label] and any(by_domain.values()):
                d = domains[i % len(domains)]
                i += 1
                while by_domain[d]:
                    r = by_domain[d].pop(0)
                    if r["group_id"] not in used:
                        picked.append(r)
                        used.add(r["group_id"])
                        break
            if len(picked) >= plan[label]:
                break
        if len(picked) < plan[label]:
            sys.exit(f"only {len(picked)} seed candidates for {label}, wanted {plan[label]}")
        seeds.extend(picked)
    for r in seeds:
        r["seed"] = True
    return seeds, used


def choose_seeds(rows, plan, seed):
    """Seed rows from dev: clean of the excluded training data, human written, documents available,
    one per conversation group, spread over domains round robin."""
    rng = random.Random(seed + 1)
    used_groups = set()
    seeds = []
    for label in sorted(plan):
        pool = [r for r in rows
                if r["split"] == "dev" and r["source_label"] == label
                and not r["excluded_train_overlap"] and r["last_turn_author"] == "human"
                and r["documents"] != "none_in_source"]
        pool.sort(key=lambda r: r["id"])
        rng.shuffle(pool)
        by_domain = collections.defaultdict(list)
        for r in pool:
            by_domain[r["domain"]].append(r)
        domains = sorted(by_domain)
        picked, i = [], 0
        while len(picked) < plan[label] and any(by_domain.values()):
            d = domains[i % len(domains)]
            i += 1
            while by_domain[d]:
                r = by_domain[d].pop(0)
                if r["group_id"] not in used_groups:
                    picked.append(r)
                    used_groups.add(r["group_id"])
                    break
        if len(picked) < plan[label]:
            sys.exit(f"only {len(picked)} seed candidates for {label}, wanted {plan[label]}")
        seeds.extend(picked)
    for r in seeds:
        r["seed"] = True
    return seeds


def full_row(r, human, human_rag, un, reference_rag=None):
    if r["documents"] == "reference+rag":
        t = reference_rag[r["source_line"] - 1]
    else:
        t = (human if r["source"] == "mtrag-human" else un)[r["source_line"] - 1]
    assert t["task_id"] == r["task_id"]
    if r["documents"] == "rag_top5":
        contexts = human_rag[r["task_id"]]["contexts"]
    else:
        contexts = t["contexts"]
    messages = [{"role": "user" if x["speaker"] == "user" else "assistant", "content": x["text"]}
                for x in t["input"]]
    # The documents go in a documents message, the shape prompt2adapter.pipeline.render reads ; their ids are kept beside it.
    messages.append({"role": "documents", "content": [c["text"] for c in contexts]})
    return {
        "id": r["id"],
        "messages": messages,
        "document_ids": [c.get("document_id", str(i)) for i, c in enumerate(contexts)],
        "label": r["label"],
        "source_label": r["source_label"],
        "documents_from": r["documents"],
    }


ROW_FIELDS = ["id", "source", "source_file", "source_line", "task_id", "conversation_id", "group_id",
              "turn", "domain", "source_label", "label", "question_type", "multi_turn",
              "last_turn_author", "n_reference_contexts", "documents", "rag_top5_has_reference",
              "test_ineligible", "last_user_sha1"]


def write_jsonl(path, rows, fields=None):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            out = {k: r[k] for k in fields} if fields else r
            f.write(json.dumps(out, ensure_ascii=False, sort_keys=False) + "\n")


def counts(rows):
    c = collections.defaultdict(collections.Counter)
    for r in rows:
        c[r["domain"]][r["source_label"]] += 1
    return {d: dict(sorted(v.items())) for d, v in sorted(c.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mtrag-dir", required=True, help="checkout of IBM/mt-rag-benchmark")
    ap.add_argument("--exclude-train-dir",
                    help="training conversations (*.jsonl.gz) whose user turns and documents are kept out of test")
    ap.add_argument("--out-dir", help="where to write a rebuilt split (not needed with --recorded)")
    ap.add_argument("--recorded", help="a recorded split directory: write --full-out rows for exactly its ids, and stop")
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--test-frac", type=float, default=0.5,
                    help="share of each test eligible (domain, label) stratum to put in test")
    ap.add_argument("--seed-plan", default=DEFAULT_SEED_PLAN, help="seeds per source label, LABEL=N,...")
    ap.add_argument("--full-out", help="also write full rows with conversation and documents here")
    ap.add_argument("--sources", default="mtrag-human,mtragun-human",
                    help="comma separated: mtrag-human, mtragun-human (version 2 uses mtrag-human only)")
    ap.add_argument("--setting", choices=("reference", "reference+rag"), default="reference",
                    help="reference: reference passages, and retrieved ones for unanswerable tasks (versions 1 "
                         "and 2); reference+rag: MTRAG's Reference + RAG file, the same 5 retrieved passages "
                         "kind for every task (version 3)")
    ap.add_argument("--exclude-domains", default="govt",
                    help="comma separated domains kept out of test; empty keeps every domain (version 3)")
    ap.add_argument("--dev", choices=("pool", "seeds"), default="pool",
                    help="pool: dev is every row not in test (version 1); seeds: dev is the seeds alone, "
                         "chosen before test, and the rest is left out (version 2)")
    args = ap.parse_args()
    sources = [x.strip() for x in args.sources.split(",") if x.strip()]
    EXCLUDED_DOMAINS.clear()
    EXCLUDED_DOMAINS.update(x.strip() for x in args.exclude_domains.split(",") if x.strip())

    train_turns, train_docs, _ = load_train(args.exclude_train_dir) if args.exclude_train_dir else (set(), set(), {})
    reference_rag = None
    if args.setting == "reference+rag":
        rows, reference_rag = build_reference_rag_rows(args.mtrag_dir, train_turns, train_docs)
        human, human_rag, un = [], {}, []
    else:
        rows, human, human_rag, un = build_rows(args.mtrag_dir, train_turns, train_docs)
    rows = [r for r in rows if r["source"] in sources]
    if args.recorded:
        if not args.full_out:
            ap.error("--recorded needs --full-out")
        by_id = {r["id"]: r for r in rows}
        os.makedirs(args.full_out, exist_ok=True)
        for name in ("test", "dev", "seed"):
            path = os.path.join(args.recorded, f"{name}.ids.jsonl")
            if not os.path.isfile(path):
                continue
            recorded = read_jsonl(path)
            missing = [r["id"] for r in recorded if r["id"] not in by_id]
            if missing:
                sys.exit(f"{name}: {len(missing)} recorded ids are not in this MTRAG checkout, such as {missing[0]}")
            write_jsonl(os.path.join(args.full_out, f"{name}.jsonl"),
                        [full_row({**by_id[r["id"]], "documents": r["documents"]}, human, human_rag, un, reference_rag) for r in recorded])
            print(f"{name}: {len(recorded)} rows to {args.full_out}")
        return
    if not args.out_dir:
        ap.error("--out-dir is required unless --recorded is given")
    group_of = group_conversations(rows)
    for r in rows:
        r["group_id"] = group_of[(r["source"], r["conversation_id"])]
    left_out = []
    if args.dev == "seeds":
        # Version 2: only the binary rows, the seeds first, then test from what remains.
        rows = [r for r in rows if r["label"]]
        mark_eligibility(rows)
        seeds, reserved = choose_seeds_first(rows, parse_seed_plan(args.seed_plan), args.seed)
        assign_splits(rows, args.test_frac, args.seed, reserved=reserved)
    else:
        assign_splits(rows, args.test_frac, args.seed)
        seeds = choose_seeds(rows, parse_seed_plan(args.seed_plan), args.seed)

    rows.sort(key=lambda r: r["id"])
    test = [r for r in rows if r["split"] == "test"]
    dev = [r for r in rows if r["split"] == "dev"]
    seeds.sort(key=lambda r: r["id"])
    if args.dev == "seeds":
        seed_ids = {r["id"] for r in seeds}
        left_out = [r for r in dev if r["id"] not in seed_ids]
        dev = list(seeds)

    # Invariants the split promises.
    test_groups = {r["group_id"] for r in test}
    assert not test_groups & {r["group_id"] for r in dev}, "a group is in both test and dev"
    assert all(not r["excluded_train_overlap"] and r["domain"] not in EXCLUDED_DOMAINS for r in test)
    assert {r["id"] for r in seeds} <= {r["id"] for r in dev}

    os.makedirs(args.out_dir, exist_ok=True)
    write_jsonl(os.path.join(args.out_dir, "test.ids.jsonl"), test, ROW_FIELDS)
    write_jsonl(os.path.join(args.out_dir, "dev.ids.jsonl"), dev, ROW_FIELDS)
    write_jsonl(os.path.join(args.out_dir, "seed.ids.jsonl"), seeds, ROW_FIELDS)

    manifest = {
        "split_version": SPLIT_VERSION if args.dev == "pool" else ("3" if args.setting == "reference+rag" else "2"),
        "arguments": {"seed": args.seed, "test_frac": args.test_frac, "seed_plan": args.seed_plan,
                      "exclude_domains": sorted(EXCLUDED_DOMAINS),
                      "min_turn_chars": MIN_TURN_CHARS, "doc_prefix_chars": DOC_PREFIX_CHARS},
        "mtrag_commit": read_git_head(args.mtrag_dir),
        "setting": args.setting,
        "source_sha256": {p: sha256_file(os.path.join(args.mtrag_dir, p))
                          for p in ([REFERENCE_RAG] if args.setting == "reference+rag" else sorted(set(SOURCES.values())))
                          if os.path.isfile(os.path.join(args.mtrag_dir, p))},
        "excluded_train_data": bool(args.exclude_train_dir),
        "counts": {
            "test": {"rows": len(test), "conversations": len({(r["source"], r["conversation_id"]) for r in test}),
                     "groups": len(test_groups), "by_domain_label": counts(test)},
            "dev": {"rows": len(dev), "conversations": len({(r["source"], r["conversation_id"]) for r in dev}),
                    "groups": len({r["group_id"] for r in dev}), "by_domain_label": counts(dev)},
            "seed": {"rows": len(seeds), "by_domain_label": counts(seeds)},
        },
    }
    if args.dev == "seeds":
        manifest["arguments"].update(sources=args.sources, dev=args.dev)
        manifest["counts"]["left_out"] = {"rows": len(left_out), "groups": len({r["group_id"] for r in left_out}),
                                          "by_domain_label": counts(left_out)}
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    if args.full_out:
        os.makedirs(args.full_out, exist_ok=True)
        parts = [("test", test), ("dev", dev), ("seed", seeds)]
        for name, part in parts:
            write_jsonl(os.path.join(args.full_out, f"{name}.jsonl"),
                        [full_row(r, human, human_rag, un, reference_rag) for r in part])

    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
