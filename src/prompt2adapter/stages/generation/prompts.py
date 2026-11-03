# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The teacher prompts, read from ``configs/prompts/teacher.yaml`` so they can be read and shared
without the code. ``--prompts PATH`` on a step, or ``P2A_PROMPTS``, points at another copy.

Filling is plain ``str.format`` over named placeholders; the config's ``version`` is recorded with
every generated row and every label.
"""

import os
import random
from functools import lru_cache
from pathlib import Path

import yaml

from prompt2adapter.stages.paths import REPO_ROOT

DEFAULT = Path(REPO_ROOT) / "configs" / "prompts" / "teacher.yaml"


@lru_cache(maxsize=None)
def load(path=None):
    path = Path(path or os.environ.get("P2A_PROMPTS") or DEFAULT)
    cfg = yaml.safe_load(path.read_text())
    cfg["path"] = str(path)
    return cfg


def _fill(template, **values):
    # The shape strings carry literal JSON braces, so placeholders are substituted by name rather
    # than through str.format over the whole template.
    out = template
    for key, value in values.items():
        out = out.replace("{" + key + "}", str(value))
    return out


def render_conversation(row, cfg=None, max_documents=None, max_chars=None):
    r = (cfg or load())["render"]
    docs = []
    for m in row.get("messages", []):
        if m["role"] == "documents":
            docs = list(m["content"] or [])
    if max_documents is not None:
        docs = docs[:max_documents]
    if max_chars is not None:
        docs = [d if len(d) <= max_chars else d[:max_chars].rsplit(" ", 1)[0] + " ..." for d in docs]
    doc_text = ("\n\n".join(_fill(r["document"], n=i + 1, text=d) for i, d in enumerate(docs))
                if docs else r["no_documents"])
    turns = "\n".join(_fill(r["turn"], role=m["role"], content=m["content"])
                      for m in row.get("messages", []) if m["role"] != "documents")
    return f"{r['documents_header']}\n{doc_text}\n\n{r['conversation_header']}\n{turns}"


def label_prompt(contract, rendered_input, cfg=None):
    cfg = cfg or load()
    return _fill(cfg["label"], instruction=contract.instruction.strip(), label_definitions=contract.label_block(),
                 label_names=" or ".join(contract.label_names), input=rendered_input)


def draw_request(contract, cfg, rng, i):
    """The per-request choices for the i-th generation request."""
    docs = ""
    if contract.render == "conversation" and cfg.get("documents"):
        options = cfg["documents"]
        docs = rng.choices([o["text"] for o in options], weights=[o["weight"] for o in options])[0]
    return {"target": contract.label_names[i % len(contract.label_names)],
            "style": rng.choice(cfg["styles"]), "difficulty": rng.choice(cfg["difficulties"]), "documents": docs}


def guidance_block(items, cfg=None):
    """The person's guidance as the block the generate prompt carries, or nothing before there is any."""
    cfg = cfg or load()
    if not items:
        return ""
    return _fill(cfg["guidance"], items="\n".join(f"- {i}" for i in items)) + "\n\n"


def generation_prompt(contract, seeds, target, style, difficulty, documents="", cfg=None, render_row=None,
                      guidance=()):
    cfg = cfg or load()
    if contract.render == "conversation":
        shown = lambda s: render_conversation(s, cfg, cfg.get("seed_max_documents"), cfg.get("seed_max_document_chars"))
        shape = cfg["shape"]["conversation"]
    else:
        shown = render_row
        shape = _fill(cfg["shape"]["fields"], fields=", ".join(f'"{f}": "..."' for f in contract.input_fields))
    examples = "\n\n".join(_fill(cfg["example"], n=i + 1, label=s["label"], input=shown(s)) for i, s in enumerate(seeds))
    return _fill(cfg["generate"], description=contract.description, label_definitions=contract.label_block(),
                 examples=examples, target=target, difficulty=difficulty, style=style, documents=documents, shape=shape,
                 guidance=guidance_block(guidance, cfg), max_question_words=cfg.get("max_question_words", 25))


def rng_for(seed, teacher_model):
    return random.Random(f"{seed}:{teacher_model}")
