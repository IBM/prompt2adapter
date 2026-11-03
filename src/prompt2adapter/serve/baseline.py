# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The prompted baseline's prompt, chosen by the person in the Evaluate step.

The prompted student is what every adapter is compared against, so the person decides how it is
prompted. A run's baseline prompt is ``<run>/baseline_prompt.json``: the task flow's own
``baseline_prompt`` when it has one (set when the run is made), or a template the person writes or
pastes, starts from the prompt built from the task (``configs/prompts/teacher.yaml``, ``label``), or
has the header's teacher draft from the task description (``draft``). Without one, the prompt built
from the task is used.

A template is one user message. Its placeholders are filled from each instance:

- ``{input}``: the whole instance as the teachers see it (documents, then the conversation);
- for a conversation task, ``{documents}`` (each passage numbered ``[1]``, ``[2]``, ...),
  ``{conversation}`` (every turn before the last question, one per line) and ``{question}`` (the
  last user turn);
- for a fields task, ``{<field>}`` for each input field.

A template with none of them gets the instance after it. ``messages(c, row, prompt)`` builds one
row's request, which ``pipeline/predict`` sends for the prompted systems (``--prompt-format
baseline``) and the Compare step sends for one instance.
"""

import json
import re
import time

from prompt2adapter.pipeline import render

SOURCES = ("task", "written", "drafted", "flow")


def _path(run):
    return run / "baseline_prompt.json"


def placeholders(c):
    """The placeholders a template may use for this task, each with what it is filled with."""
    out = {"input": "the whole instance, as the teachers see it"}
    if c.render == "conversation":
        out.update(documents="the documents, each numbered [1], [2], ...; (none) when there are none",
                   conversation="the turns before the last question, one per line as role: text",
                   question="the last user turn, the question to decide on")
    else:
        out.update({f: f"the {f.replace('_', ' ')} field" for f in c.input_fields})
    return out


def default(c):
    """The prompt built from the task, with ``{input}`` where the instance goes."""
    return {"source": "task", "text": c.prompt_text("{input}")}


def load(run, c):
    path = _path(run)
    if not path.exists():
        return default(c)
    return json.loads(path.read_text())


def check(c, text):
    """Unknown placeholders in a template, as a reason to refuse it, or None."""
    names = set(placeholders(c))
    unknown = sorted({m for m in re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", text)} - names)
    if unknown:
        return (f"{', '.join('{' + u + '}' for u in unknown)} is not a placeholder of this task; "
                f"use {', '.join('{' + n + '}' for n in names)}")
    return None


def save(run, c, body):
    """Set the run's baseline prompt. Body: ``source`` (task, written or drafted) and ``text``."""
    source = body.get("source")
    if source not in SOURCES:
        raise ValueError(f"source is one of {', '.join(SOURCES)}")
    text = str(body.get("text") or "").strip()
    if not text:
        raise ValueError("the prompt is empty")
    why = check(c, text)
    if why:
        raise ValueError(why)
    prompt = {"source": source, "text": text, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _path(run).write_text(json.dumps(prompt, indent=1))
    return prompt


def reset(run):
    _path(run).unlink(missing_ok=True)


def _values(c, row):
    values = {"input": render.render(c, row)}
    if c.render == "conversation":
        docs = render.documents_of(row)
        turns = render.turns_of(row)
        values["documents"] = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(docs)) if docs else "(none)"
        values["conversation"] = "\n".join(f"{m['role']}: {m['content']}" for m in turns[:-1]) or "(none)"
        values["question"] = turns[-1]["content"] if turns else ""
    else:
        values.update({f: str(row.get(f, "")) for f in c.input_fields})
    return values


def fill(c, text, row):
    values = _values(c, row)
    used = [k for k in values if "{" + k + "}" in text]
    if not used:
        return f"{text}\n\n{values['input']}"
    # Each placeholder is replaced once, by name, so braces inside an instance are never read as one.
    pattern = re.compile(r"\{(" + "|".join(map(re.escape, used)) + r")\}")
    return pattern.sub(lambda m: values[m.group(1)], text)


def messages(c, row, prompt):
    """One row's chat messages under a baseline prompt."""
    return [{"role": "user", "content": fill(c, prompt["text"], row)}]


def draft_request(c):
    """The request that asks a teacher to draft a baseline prompt from the task."""
    names = ", ".join("{" + n + "}" for n in placeholders(c))
    guide = "\n".join(f"- {{{k}}}: {v}" for k, v in placeholders(c).items())
    return (f"Write a prompt that asks a language model to make this decision for one instance.\n\n"
            f"Task: {c.description}\n\n{c.instruction}\n\nLabels:\n{c.label_block()}\n\n"
            f"The prompt is a template. Mark where the instance's parts go with these placeholders, using each "
            f"at most once; prefer the specific ones over {{input}}:\n{guide}\n\n"
            f"The prompt must define each label, tell the model to base its decision only on what the instance "
            f"says, and end by asking for exactly one of: {', '.join(c.label_names)}. Write only the prompt, "
            f"with no preamble and no explanation, using only these placeholders: {names}.")
