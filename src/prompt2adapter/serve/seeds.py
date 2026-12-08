# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The seed box of Generate and annotate: a demo run's seeds are exactly the rows in ``seeds.jsonl``,
the list the page shows. Nothing else is shown to the writers as an example, and nothing else
counts as the person's labeled handful (docs/design.md).

A seed comes from one of four places, recorded in its ``source``: the task's examples when the run
was created, a file the person uploaded or text they pasted (JSONL or CSV, in the task's input
shape), a row written by hand, or a row the header's teacher wrote (``serve/samples.py``). A row the
teacher wrote waits with ``kept: false`` until the person keeps it; only kept rows are seeds.

Every row is checked against the contract before it is added (``check_row``), and a refused row is
reported with the reason. A row with the same input as a test row is refused, since test is never
shown, written from or trained on.

    JSONL, one object per line:  {"label": "answerable", "messages": [{"role": "documents", "content": ["..."]},
                                  {"role": "user", "content": "..."}]}
    CSV for a conversation task: label, question, and optionally documents (passages separated by a
                                  blank line), conversation (earlier turns, one "user: ..." or
                                  "assistant: ..." per line), id; or a messages column holding JSON
    CSV for a fields task:       label, one column per input field, and optionally id
"""

import csv
import hashlib
import io
import json
import re
import threading
import time

from prompt2adapter.pipeline import render, runs

LOCK = threading.RLock()
SOURCES = ("the task's examples", "uploaded", "pasted", "written by you", "header teacher")


def path(run):
    return run / "seeds.jsonl"


def load(run):
    return runs.read_jsonl(path(run)) if path(run).exists() else []


def kept(run, c):
    """The run's seeds: the rows the person kept, with a label of the task."""
    return [r for r in load(run) if r.get("kept", True) and r.get("label") in c.label_names]


def save(run, rows):
    runs.write_jsonl(path(run), rows)


def _norm(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def input_of(c, row):
    return {f: row[f] for f in c.input_fields if f in row}


def text_sha(c, row):
    """A short hash of a row's input, so a teacher's vote is known to be for this content."""
    return hashlib.sha1(json.dumps(input_of(c, row), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def _test_index(run, c):
    test = runs.read_jsonl(run / "splits" / "test.jsonl") if (run / "splits" / "test.jsonl").exists() else []
    return {r["id"] for r in test}, {_norm(render.render(c, r)) for r in test}


def clean_input(c, row):
    """``(input, None)`` with the row's input in the contract's shape, or ``(None, reason)``.

    A conversation is a documents message first (empty when there are none), then the turns, the
    last of them the user's question; documents given as one string are one passage."""
    if c.render != "conversation":
        out = {}
        for f in c.input_fields:
            v = row.get(f)
            if not isinstance(v, str) or not v.strip():
                return None, f"no text in field {f!r}"
            out[f] = v.strip()
        return out, None
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None, "no messages"
    docs, turns = [], []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "documents"):
            return None, "a message's role is not user, assistant or documents"
        if m["role"] == "documents":
            content = m.get("content") or []
            content = [content] if isinstance(content, str) else content
            if not isinstance(content, list) or not all(isinstance(d, str) for d in content):
                return None, "the documents are not a list of passages"
            docs += [d.strip() for d in content if d.strip()]
        elif isinstance(m.get("content"), str) and m["content"].strip():
            turns.append({"role": m["role"], "content": m["content"].strip()})
    if not turns:
        return None, "no user or assistant turn with text"
    if turns[-1]["role"] != "user":
        return None, "the last turn must be the user's question"
    return {"messages": [{"role": "documents", "content": docs}] + turns}, None


def check_row(c, row, test_index, taken):
    """``(seed, None)`` for a usable row, or ``(None, reason)``. ``taken`` holds the normalized
    inputs already in the box, so a repeat is refused."""
    if not isinstance(row, dict):
        return None, "not an object"
    label = str(row.get("label") or "").strip()
    if label not in c.label_names:
        return None, f"label {label or '(none)'!r} is not one of {', '.join(c.label_names)}"
    inp, why = clean_input(c, row)
    if inp is None:
        return None, why
    test_ids, test_texts = test_index
    text = _norm(render.render(c, inp))
    if str(row.get("id") or "") in test_ids or text in test_texts:
        return None, "the same input as a test row; test rows are never shown or trained on"
    if text in taken:
        return None, "already a seed"
    rid = str(row.get("id") or "").strip() or f"seed:{text_sha(c, inp)}"
    return {"id": rid, "label": label, **inp}, None


def _split_turns(text):
    turns = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(user|assistant)\s*:\s*(.*)$", line, re.I)
        if m:
            turns.append({"role": m.group(1).lower(), "content": m.group(2)})
        elif turns:
            turns[-1]["content"] += " " + line
    return turns


def _from_csv_row(c, r):
    r = {str(k or "").strip().lower(): (v or "") for k, v in r.items()}
    out = {"label": r.get("label", "").strip()}
    if r.get("id", "").strip():
        out["id"] = r["id"].strip()
    if c.render != "conversation":
        out.update({f: r.get(f.lower(), "") for f in c.input_fields})
        return out
    if r.get("messages", "").strip():
        try:
            out["messages"] = json.loads(r["messages"])
        except json.JSONDecodeError:
            out["messages"] = None
        return out
    docs = [d.strip() for d in re.split(r"\n\s*\n", r.get("documents", "")) if d.strip()]
    question = r.get("question", "").strip()
    out["messages"] = ([{"role": "documents", "content": docs}] + _split_turns(r.get("conversation", ""))
                       + ([{"role": "user", "content": question}] if question else []))
    return out


def parse_text(c, text, filename=""):
    """The rows in an upload or a paste, each as ``(where, row or None, reason)``. JSONL (or a JSON
    list) when the name ends in .jsonl or .json or the text starts with ``{`` or ``[``; else CSV."""
    text = (text or "").lstrip("﻿")
    first = text.lstrip()[:1]
    if filename.lower().endswith((".jsonl", ".json")) or first in ("{", "["):
        if first == "[":
            try:
                items = json.loads(text)
            except json.JSONDecodeError as e:
                return [("the text", None, f"not JSON: {e.msg}")]
            return [(f"item {i + 1}", x, None) for i, x in enumerate(items if isinstance(items, list) else [items])]
        out = []
        for i, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            try:
                out.append((f"line {i + 1}", json.loads(line), None))
            except json.JSONDecodeError as e:
                out.append((f"line {i + 1}", None, f"not JSON: {e.msg}"))
        return out
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "label" not in [str(f).strip().lower() for f in reader.fieldnames]:
        return [("the header", None, "a CSV needs a header line with a label column")]
    # Line numbers count the header as line 1; a quoted cell may span lines, so this is the row's last line.
    return [(f"line {reader.line_num}", _from_csv_row(c, r), None) for r in reader]


def add(run, c, items, source):
    """Check and add rows, each ``(where, row or None, reason)``; returns ``{added, refused}``. A row
    from the header's teacher is added with ``kept: false``; any other with ``kept: true``."""
    with LOCK:
        current = load(run)
        taken = {_norm(render.render(c, r)) for r in current}
        ids = {r["id"] for r in current}
        index = _test_index(run, c)
        added, refused = [], []
        for where, row, why in items:
            seed, why = (None, why) if row is None else check_row(c, row, index, taken)
            if seed is None:
                refused.append({"where": where, "reason": why})
                continue
            if seed["id"] in ids:
                seed["id"] = f"{seed['id']}:{text_sha(c, seed)}"
            extra = {k: row[k] for k in ("target", "teacher_label", "writer", "style", "difficulty", "temperature") if k in row}
            seed.update(extra, source=source, kept=source != "header teacher", added=time.strftime("%Y-%m-%dT%H:%M:%S"))
            taken.add(_norm(render.render(c, seed)))
            ids.add(seed["id"])
            current.append(seed)
            added.append(seed)
        save(run, current)
        return {"added": added, "refused": refused}


def update(run, c, rid, label=None, new_input=None, keep=None):
    """Relabel, edit or keep one seed; returns it. An edit is checked like a new row."""
    with LOCK:
        current = load(run)
        i = next((k for k, r in enumerate(current) if r["id"] == rid), None)
        if i is None:
            raise KeyError(f"no seed {rid}")
        row = dict(current[i])
        if label is not None:
            if label not in c.label_names:
                raise ValueError(f"label {label!r} is not one of {', '.join(c.label_names)}")
            row["label"] = label
        if new_input is not None:
            others = {_norm(render.render(c, r)) for k, r in enumerate(current) if k != i}
            seed, why = check_row(c, {**new_input, "label": row["label"], "id": rid}, _test_index(run, c), others)
            if seed is None:
                raise ValueError(why)
            for f in c.input_fields:
                row.pop(f, None)
            row.update(input_of(c, seed), edited=True)
        if keep is not None:
            row["kept"] = bool(keep)
        current[i] = row
        save(run, current)
        return row


def remove(run, rid):
    """Take a seed out of the box. It is kept in ``seeds_removed.jsonl``, for the record only."""
    with LOCK:
        current = load(run)
        gone = [r for r in current if r["id"] == rid]
        if not gone:
            raise KeyError(f"no seed {rid}")
        save(run, [r for r in current if r["id"] != rid])
        with open(run / "seeds_removed.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**gone[0], "removed": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False) + "\n")
        return gone[0]
