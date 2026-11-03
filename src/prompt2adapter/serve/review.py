# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The review state of a demo run's generated rows, in ``review.json``: one entry per row, which the
page shows and the person changes, and from which ``filtered.jsonl`` (what trains) is rebuilt.

A row enters the state once all three teachers have voted on it, with a state the generation mode
gives it:

- ``review_all``: every row is ``pending`` until the person acts on it;
- ``problematic``: a row the teachers split on, or one a filter flags, is ``pending``; a unanimous,
  unflagged row is ``accepted``;
- ``trust``: a unanimous, unflagged row is ``accepted``; any other is ``dropped``.

The filters (``filters.run_filters``: no majority, exact and near duplicates, close to a test row)
run once at the end of each generation job, since a pass costs seconds; a row a filter flags then
moves from ``accepted`` to ``pending`` (problematic) or ``dropped`` (trust), unless the person has
acted on it.

The person's actions: ``good`` (the majority label is right), ``relabeled`` (another label),
``edited`` (new content, with the person's label), ``removed``, and ``restore`` (back to what the
mode gave). What trains (``training_source``): rows marked good, relabeled or edited, with the
person's label and content; and ``accepted`` rows with the majority label. Pending, dropped and
removed rows never train, nor does a row too close to a test row, whatever its state.
"""

import json
import os
import threading
import time

from prompt2adapter.pipeline import runs

LOCK = threading.RLock()
MODES = ("review_all", "problematic", "trust")
PERSON_STATES = ("good", "relabeled", "edited")
STATES = ("pending",) + PERSON_STATES + ("removed", "accepted", "dropped")
# A row this close to a test row never trains, even if the person marks it good.
NEVER_TRAINS = ("close_to_test",)


def path(run):
    return run / "review.json"


def load(run):
    p = path(run)
    return json.loads(p.read_text()) if p.exists() else {"rows": {}, "next_seq": 0}


def save(run, state):
    """Written to a temporary file, then renamed over the old one, so a reader never sees half."""
    p = path(run)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, p)


def by_mode(mode, unanimous, label, flags):
    """The state a generation mode gives a row."""
    clean = bool(unanimous) and label is not None and not flags
    if mode == "review_all":
        return "pending"
    if mode == "problematic":
        return "accepted" if clean else "pending"
    if mode == "trust":
        return "accepted" if clean else "dropped"
    raise ValueError(f"no mode {mode!r}; one of {', '.join(MODES)}")


def add_row(run, row, mode, round_number):
    """Record a row once its three votes are in; returns its entry."""
    with LOCK:
        state = load(run)
        if row["id"] in state["rows"]:
            return state["rows"][row["id"]]
        entry = {"seq": state["next_seq"], "round": round_number, "mode": mode, "by": "mode",
                 "majority": row["label"], "unanimous": row["unanimous"], "votes": row["votes"], "flags": [],
                 "state": by_mode(mode, row["unanimous"], row["label"], []), "label": None,
                 "added": time.strftime("%Y-%m-%dT%H:%M:%S")}
        state["rows"][row["id"]] = entry
        state["next_seq"] += 1
        save(run, state)
        return entry


def apply_flags(run, flags):
    """Set each row's filter flags (``{id: [reason]}``; rows missing have none), and move the rows
    the person has not acted on to the state their mode gives with those flags."""
    with LOCK:
        state = load(run)
        for rid, e in state["rows"].items():
            e["flags"] = list(flags.get(rid, []))
            if e["by"] == "mode":
                e["state"] = by_mode(e["mode"], e["unanimous"], e["majority"], e["flags"])
        save(run, state)


def update_votes(run, joined):
    """After relabeling with a new definition: each row's votes, majority and unanimity, and the
    state its mode gives, for rows the person has not acted on."""
    with LOCK:
        state = load(run)
        for r in joined:
            e = state["rows"].get(r["id"])
            if e is None:
                continue
            e.update(majority=r["label"], unanimous=r["unanimous"], votes=r["votes"])
            if e["by"] == "mode":
                e["state"] = by_mode(e["mode"], e["unanimous"], e["majority"], e["flags"])
        save(run, state)


def act(run, c, rid, action, label=None, new_input=None):
    """The person's action on one row: good, relabel, edit, remove or restore; returns the entry."""
    with LOCK:
        state = load(run)
        e = state["rows"].get(rid)
        if e is None:
            raise KeyError(f"no generated row {rid}")
        if label is not None and label not in c.label_names:
            raise ValueError(f"label {label!r} is not one of {', '.join(c.label_names)}")
        if action == "good":
            if e["majority"] is None and e.get("input") is None:
                raise ValueError("the teachers have no majority on this row; choose its label instead")
            e.update(state="good", label=e["majority"], by="person")
            e.pop("input", None)
        elif action == "relabel":
            if label is None:
                raise ValueError("relabel needs a label")
            e.update(state="edited" if e.get("input") else "relabeled", label=label, by="person")
        elif action == "edit":
            if new_input is None:
                raise ValueError("edit needs the new content")
            e.update(state="edited", label=label or e.get("label") or e["majority"], input=new_input, by="person")
            if e["label"] is None:
                raise ValueError("choose a label for the edited row")
        elif action == "remove":
            e.update(state="removed", by="person")
        elif action == "restore":
            e.update(state=by_mode(e["mode"], e["unanimous"], e["majority"], e["flags"]), label=None, by="mode")
            e.pop("input", None)
        else:
            raise ValueError(f"no action {action!r}")
        e["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save(run, state)
        return e


def counts(run):
    state = load(run)
    out = {s: 0 for s in STATES}
    for e in state["rows"].values():
        out[e["state"]] += 1
    out["total"] = len(state["rows"])
    out["by_mode"] = {m: sum(1 for e in state["rows"].values() if e["mode"] == m and e["state"] == "accepted")
                      for m in MODES}
    return out


def _read(path):
    """A JSONL file a job may be appending to: a last line still being written is skipped."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise
    return out


def generated_rows(run):
    """Every generated row with its three votes, in the order they arrived: each round's
    ``joined.jsonl``, or for a round still running, its ``stream.jsonl``."""
    out = {}
    rounds = sorted((p for p in (run / "generated").glob("round_*") if p.is_dir()),
                    key=lambda p: int(p.name.split("_")[1])) if (run / "generated").exists() else []
    for d in rounds:
        for name in ("joined.jsonl", "stream.jsonl"):
            if (d / name).exists():
                out.update({r["id"]: r for r in _read(d / name)})
                break
    return out


def page_rows(run, c, since=0):
    """The rows from position ``since`` on, as the page shows them: input (the person's edit when
    there is one), the three votes, the majority, the state and the flags."""
    state = load(run)
    rows = generated_rows(run)
    out = []
    for rid, e in sorted(state["rows"].items(), key=lambda kv: kv[1]["seq"]):
        if e["seq"] < since or rid not in rows:
            continue
        r = rows[rid]
        shown = e.get("input") or {f: r[f] for f in c.input_fields if f in r}
        out.append({"id": rid, **shown, **{k: e.get(k) for k in ("seq", "round", "mode", "state", "label", "majority",
                                                                  "unanimous", "votes", "flags", "by")},
                    "edited": bool(e.get("input")), "writer": r.get("writer"), "target": r.get("target"),
                    "style": r.get("style"), "difficulty": r.get("difficulty")})
    return out


def trains(e):
    if any(f in NEVER_TRAINS for f in e.get("flags", [])):
        return False
    return e["state"] in PERSON_STATES or (e["state"] == "accepted" and e["majority"] is not None)


def training_source(run, c):
    """The rows that may train, in the shape ``filtered.jsonl`` holds: a person's rows with their
    content and ``reviewed_by_person``, so certification leaves them out of its strata; accepted rows
    as the teachers labeled them. ``export.training_rows`` then takes the person's labels from
    ``tasks.person_labels``, which reads this state."""
    state = load(run)
    rows = generated_rows(run)
    out = []
    for rid, e in sorted(state["rows"].items(), key=lambda kv: kv[1]["seq"]):
        if rid not in rows or not trains(e):
            continue
        r = dict(rows[rid])
        if e["state"] in PERSON_STATES:
            if e.get("input"):
                for f in c.input_fields:
                    r.pop(f, None)
                r.update(e["input"])
            r.update(reviewed_by_person=True, review_state=e["state"])
        else:
            r.update(review_state="accepted", accepted_by_mode=e["mode"])
        out.append(r)
    return out


def rebuild(run, c):
    """Write ``filtered.jsonl`` from the review state; returns how many rows may train."""
    with LOCK:
        rows = training_source(run, c)
        runs.write_jsonl(run / "filtered.jsonl", rows)
        return len(rows)


def sources(run):
    """What would train, by where its label comes from: the person's good, relabeled and edited rows,
    and the rows accepted by each mode."""
    state = load(run)
    out = {}
    for e in state["rows"].values():
        if trains(e):
            key = e["state"] if e["state"] in PERSON_STATES else f"accepted ({e['mode'].replace('_', ' ')})"
            out[key] = out.get(key, 0) + 1
    return out
