# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The teachers write new inputs, then every teacher labels every row, in rounds.

Generation runs in small rounds a person steers (docs/design.md): round k
writes into ``generated/round_<k>/``, its requests carry the person's guidance so far
(``guidance.yaml`` in the run) and its seeds include rows the person has labeled, and only its own
rows are labeled and joined. ``generated.jsonl`` is every round's joined rows together. A run with
no rounds keeps the flat layout, ``generated/written.<teacher>.jsonl``.

Writing: each request asks one teacher, chosen round robin, for one input of a target label, shown
a few seeds (sampled from the seed split, varied per request), a style and a difficulty, so rows do
not all look alike. Targets are balanced across labels. The intended label is
kept, but it is only the writer's intent: the row's label is the teachers' majority vote, taken in
a second pass where all three label every generated row blind.

Each teacher runs in its own process (one vLLM model per process), so ``write`` and ``label`` are
called once per teacher and ``join`` once; ``stages/generate.py`` is the command line that does so.

``write`` appends to ``generated/written.<teacher>.jsonl``; ``label`` reads every written file and
writes ``generated/votes.<teacher>.jsonl``; ``join`` writes ``generated.jsonl`` with the majority
label and every vote.
"""

import glob
import hashlib
import json
import re

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render, runs
from prompt2adapter.stages.generation import prompts
from prompt2adapter.stages.generation import teachers as teachers_mod


def _row_id(teacher, i, payload):
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]
    return f"gen:{teacher.slug}:{i}:{digest}"


# A malformation Qwen3.8-27B writes in about a third of its conversations: the documents message
# with its key dropped, ``{"role": "documents": [...]}`` or ``{"role": "documents", [...]}``. It is
# repaired rather than the row dropped, since nothing else about such a reply is wrong.
_DOCS_WITHOUT_KEY = re.compile(r'"role"\s*:\s*"documents"\s*[:,]\s*\[')


# A writer's own label on a document: "[1]", "(1)", "1." or "1)", "Document 1:", "Doc 1 -",
# "Passage 1:", at the start of the text.
_DOC_NUMBER = re.compile(r"^\s*(?:\[\d+\]|\(\d+\)|\d+[.)]|(?:document|doc|passage)\s*\d+\s*[:.\-])\s*", re.I)


def unnumbered(text):
    return _DOC_NUMBER.sub("", str(text), count=1).strip()


def parse_input(contract, text):
    """The JSON object a writer returned, or None if it is not one with the contract's fields."""
    text = (text or "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    # Granite 4.2 30B, writing without a schema to constrain it (the demo's local mode), sometimes
    # doubles the braces, as in a format string: {{"text": "..."}}. One level is taken off.
    while text[start:start + 2] == "{{" and text[end - 1:end + 1] == "}}":
        start, end = start + 1, end - 1
    body = _DOCS_WITHOUT_KEY.sub('"role": "documents", "content": [', text[start:end + 1])
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or any(f not in obj for f in contract.input_fields):
        return None
    if contract.render == "conversation":
        msgs = obj["messages"]
        if not isinstance(msgs, list) or not msgs:
            return None
        # Gemma 4 31B puts the documents in a top level "documents" key rather than a documents
        # message; both are accepted. Writers also number the documents themselves ("[1] ...",
        # "Document 1: ...", mostly Gemma), in either place, and the
        # numbering is dropped, since rendering adds its own and real retrieved passages carry none.
        top = obj.get("documents")
        clean, docs = [], ([unnumbered(d) for d in top if str(d).strip()] if isinstance(top, list) else [])
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "documents"):
                return None
            if m["role"] == "documents":
                docs = docs or [unnumbered(d) for d in (m.get("content") or []) if str(d).strip()]
            elif isinstance(m.get("content"), str) and m["content"].strip():
                clean.append({"role": m["role"], "content": m["content"].strip()})
        if not clean or clean[-1]["role"] != "user":
            return None
        # The stored shape: turns, then the documents message last.
        obj = {"messages": clean + [{"role": "documents", "content": docs}]}
    return obj


def round_dir(run, round_number=None):
    """Where a round's files go; the run's generated/ itself for a run without rounds."""
    return run / "generated" / f"round_{round_number}" if round_number else run / "generated"


def load_guidance(run):
    """The person's guidance so far: a list of short instructions, from ``guidance.yaml``."""
    import yaml

    path = run / "guidance.yaml"
    if not path.exists():
        return []
    return [str(g).strip() for g in (yaml.safe_load(path.read_text()) or {}).get("guidance", []) if str(g).strip()]


def run_prompts(run):
    """The prompt config a run's writers use: the run's own ``prompts.yaml`` when it has one (the demo
    writes one with task specific settings, such as always including documents), else the default."""
    path = run / "prompts.yaml"
    return prompts.load(str(path)) if path.exists() else prompts.load()


def person_seeds(run, c):
    """Rows the person labeled with a task label, as seeds, with that label: the run's
    ``examples.jsonl`` (the examples the person gave when describing the task), then ``labels.json``."""
    import json as _json

    out = [r for r in (runs.read_jsonl(run / "examples.jsonl") if (run / "examples.jsonl").exists() else [])
           if r.get("label") in c.label_names]
    path = run / "labels.json"
    if not path.exists():
        return out
    labels = _json.loads(path.read_text())
    rows = {r["id"]: r for r in runs.read_jsonl(run / "generated.jsonl")} if (run / "generated.jsonl").exists() else {}
    for extra in (run / "person_seed_rows.jsonl",):
        if extra.exists():
            rows.update({r["id"]: r for r in runs.read_jsonl(extra)})
    for rid, v in sorted(labels.items()):
        if v.get("label") in c.label_names and rid in rows:
            out.append({**rows[rid], "label": v["label"]})
    return out


def write_requests(run, c, teacher, n, seed=0, round_number=None):
    """The ``n`` generation requests one teacher makes in a round: seeds, target, style, difficulty
    and documents drawn per request, and the prompt. Shared by ``write`` and the demo server, which
    sends the same requests to a served teacher.

    A run with ``seeds.jsonl`` (a demo run) shows the writers exactly those rows, the list the
    person sees and edits in the seed box. Any other run shows its split's seeds, plus every row the
    person has labeled, which are shown first when drawn."""
    cfg = run_prompts(run)
    guidance = load_guidance(run) if round_number else []
    if (run / "seeds.jsonl").exists():
        # A seed the header's teacher wrote waits in the box until the person keeps it.
        mine, base = [], [r for r in runs.read_jsonl(run / "seeds.jsonl")
                          if r.get("label") in c.label_names and r.get("kept", True)]
    else:
        mine = person_seeds(run, c) if round_number else []
        base = runs.read_jsonl(run / "splits" / "seed.jsonl")
    rng = prompts.rng_for(f"{seed}:{round_number}", teacher.model)
    k = cfg["seeds_per_request"]
    requests = []
    for i in range(n):
        from_person = rng.sample(mine, min(len(mine), k // 2)) if mine else []
        # A person's example may also be a split seed; it is not shown twice.
        taken = {s["id"] for s in from_person}
        pool = [b for b in base if b["id"] not in taken] if taken & {b["id"] for b in base} else base
        shown = from_person + rng.sample(pool, min(k - len(from_person), len(pool)))
        rng.shuffle(shown)
        choice = prompts.draw_request(c, cfg, rng, i)
        requests.append({**choice, "seed_ids": [s["id"] for s in shown],
                         "prompt": prompts.generation_prompt(c, shown, choice["target"], choice["style"],
                                                             choice["difficulty"], choice["documents"], cfg,
                                                             render_row=lambda r: render.render(c, r),
                                                             guidance=guidance)})
    return requests, len(guidance)


def written_records(c, teacher, requests, replies, round_number, guidance, backend, prompt_version=None, first=0):
    """One record per request: the parsed input when the reply is one, and the reply itself always.
    ``first`` is the first request's position in its round, for a caller that records one at a time."""
    prompt_version = prompt_version or teachers_mod.prompt_version()
    out = []
    for i, (r, text) in enumerate(zip(requests, replies), start=first):
        obj = parse_input(c, text)
        rec = {"id": _row_id(teacher, f"r{round_number}.{i}" if round_number else i, obj or text),
               "round": round_number, "guidance": guidance, "writer": teacher.model, "backend": backend,
               "writer_revision": teacher.revision, "writer_license": teacher.license,
               "prompt_version": prompt_version, "target": r["target"], "style": r["style"],
               "difficulty": r["difficulty"], "documents_instruction": r["documents"],
               "seed_ids": r["seed_ids"], "parsed": obj is not None}
        # The reply is kept whatever the parse, so a parser fix can be applied without
        # regenerating (``reparse``).
        rec["raw"] = text
        if obj is not None:
            rec.update(obj)
        out.append(rec)
    return out


def write(run, teacher, n, seed=0, round_number=None, backend="vllm"):
    from prompt2adapter.pipeline import backends

    c = contract_mod.load(run / "contract.yaml")
    cfg = run_prompts(run)
    requests, guidance = write_requests(run, c, teacher, n, seed, round_number)
    llm = backends.get(backend, teacher.model, revision=teacher.revision)
    g = cfg["sampling"]["generate"]
    # The model's own sampling settings, unless the prompt config sets some (configs/prompts/teacher.yaml).
    replies = llm.generate([[{"role": "user", "content": r["prompt"]}] for r in requests], temperature=g.get("temperature"),
                           top_p=g.get("top_p"), seed=seed, thinking=teacher.thinking,
                           max_tokens=g["max_tokens"] + (g["extra_tokens_when_thinking"] if teacher.thinking else 0))
    records = written_records(c, teacher, requests, [t[0] for t in replies], round_number, guidance, backend,
                              str(run_prompts(run)["version"]))
    out_path = round_dir(run, round_number) / f"written.{teacher.slug}.jsonl"
    runs.write_jsonl(out_path, records)
    print(json.dumps({"phase": "write", "teacher": teacher.model, "requested": n,
                      "parsed": sum(r["parsed"] for r in records), "path": str(out_path)}))


def label(run, teacher, samples=None, round_number=None, backend="vllm"):
    from prompt2adapter.pipeline import backends

    c = contract_mod.load(run / "contract.yaml")
    where = round_dir(run, round_number)
    rows = []
    for path in sorted(glob.glob(str(where / "written.*.jsonl"))):
        rows.extend(r for r in runs.read_jsonl(path) if r["parsed"])
    # Dev is labeled too, so the votes can be checked against people's labels.
    dev = runs.read_jsonl(run / "splits" / "dev.jsonl")
    llm = backends.get(backend, teacher.model, revision=teacher.revision)
    out = where / f"votes.{teacher.slug}.jsonl"
    with open(out, "w") as f:
        for v in teachers_mod.label_rows(c, rows + dev, teacher, llm=llm, samples=samples):
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    print(json.dumps({"phase": "label", "teacher": teacher.model, "rows": len(rows), "dev": len(dev), "path": str(out)}))


def join(run, round_number=None):
    where = round_dir(run, round_number)
    written = {}
    for path in sorted(glob.glob(str(where / "written.*.jsonl"))):
        written.update({r["id"]: r for r in runs.read_jsonl(path) if r["parsed"]})
    vote_files = sorted(glob.glob(str(where / "votes.*.jsonl")))
    votes = teachers_mod.join_votes(vote_files)
    samples = {}
    for path in vote_files:
        for v in runs.read_jsonl(path):
            samples.setdefault(v["id"], {})[v["teacher"]] = v["samples"]
    n_teachers = len(vote_files)
    rows = []
    for rid, row in written.items():
        v = votes.get(rid)
        if not v or len(v["votes"]) < n_teachers:
            continue
        rows.append({**row, "label": v["label"], "unanimous": v["unanimous"], "votes": v["votes"],
                     "samples": samples.get(rid, {}), "label_source": "teacher_majority"})
    dev_votes = {rid: v for rid, v in votes.items() if rid not in written}
    runs.write_jsonl(where / "dev_votes.jsonl", [{"id": rid, **v} for rid, v in sorted(dev_votes.items())])
    if round_number:
        runs.write_jsonl(where / "joined.jsonl", rows)
        # generated.jsonl is every round's rows together, so the filters and marking read one file.
        rows = [r for p in sorted(glob.glob(str(run / "generated" / "round_*" / "joined.jsonl")),
                                  key=lambda p: int(p.split("round_")[1].split("/")[0]))
                for r in runs.read_jsonl(p)]
    runs.write_jsonl(run / "generated.jsonl", rows)
    summary = {"phase": "join", "round": round_number, "teachers": n_teachers, "rows": len(rows),
               "unanimous": sum(r["unanimous"] for r in rows), "no_majority": sum(r["label"] is None for r in rows),
               "path": str(run / "generated.jsonl")}
    print(json.dumps(summary))
    return summary


def reparse(run, teacher):
    """Parse a teacher's written replies again with the current parser, where the replies were kept."""
    c = contract_mod.load(run / "contract.yaml")
    path = run / "generated" / f"written.{teacher.slug}.jsonl"
    rows, changed = [], 0
    for r in runs.read_jsonl(path):
        if "raw" not in r:
            rows.append(r)
            continue
        obj = parse_input(c, r["raw"])
        base = {k: v for k, v in r.items() if k not in ("messages",) + tuple(c.input_fields)}
        new = {**base, "parsed": obj is not None, **(obj or {})}
        changed += new != r
        rows.append(new)
    runs.write_jsonl(path, rows)
    return {"teacher": teacher.model, "rows": len(rows), "parsed": sum(r["parsed"] for r in rows), "changed": changed}
