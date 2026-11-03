# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Sample inputs for the first step, "Describe the task": a few rows the served model writes from
the task as the person has described it so far, so they can see what the task looks like before
any generation round, and keep the ones they like as examples.

The prompts are the pipeline's own (``configs/prompts/teacher.yaml``): the ``generate`` prompt, with
the flow's examples as seeds and the person's note in place of the run's guidance, then the
``label`` prompt, so each sample carries the label the writer was asked for and the label the same
model gives it blind. Where the two differ, the description or the definitions are likely unclear,
which is what this step is for. Nothing here is written to a run.
"""

import random

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render
from prompt2adapter.stages.generation import prompts
from prompt2adapter.stages.generation import writing

MAX_SAMPLES = 6


def contract_of(flow):
    """The flow's contract as a ``Contract``, without a file; raises ContractError when unusable."""
    raw = flow["contract"]
    c = contract_mod.Contract(
        name=raw.get("name") or "task", output_type=raw.get("output_type", "classification"),
        description=str(raw.get("description", "")).strip(), instruction=str(raw.get("instruction", "")).strip(),
        labels=[contract_mod.Label(l["name"], str(l.get("definition", "")).strip(), str(l.get("key", "")).lower())
                for l in raw.get("labels") or []],
        input_fields=list((raw.get("input") or {}).get("fields") or ["messages"]),
        render=(raw.get("input") or {}).get("render", "conversation"),
        adapter_output=raw.get("adapter_output", "label"), headline_label=raw.get("headline_label"))
    contract_mod.validate(c)
    if not c.description:
        raise contract_mod.ContractError("describe the task before asking for samples")
    return c


def requests(flow, n, note="", seed=0):
    """The ``n`` writer requests for a flow: one per sample, targets alternating across labels."""
    c = contract_of(flow)
    cfg = prompts.load()
    rng = random.Random(seed)
    examples = [e for e in flow.get("examples") or [] if e.get("label") in c.label_names]
    out = []
    for i in range(max(1, min(int(n), MAX_SAMPLES))):
        choice = prompts.draw_request(c, cfg, rng, i)
        shown = rng.sample(examples, min(cfg["seeds_per_request"], len(examples)))
        text = prompts.generation_prompt(c, shown, choice["target"], choice["style"], choice["difficulty"],
                                         choice["documents"], cfg, render_row=lambda r: render.render(c, r),
                                         guidance=[note] if note.strip() else ())
        out.append({**choice, "prompt": text})
    return c, out


def parse(c, text):
    """A written reply as an example row, or None when it is not one."""
    obj = writing.parse_input(c, text)
    if obj is None:
        return None
    if c.render == "conversation":
        # The flow's examples keep the documents message first, as the annotation pages show it.
        docs = [m for m in obj["messages"] if m["role"] == "documents"]
        obj = {"messages": docs + [m for m in obj["messages"] if m["role"] != "documents"]}
    return obj


def label_messages(c, row):
    return [{"role": "user", "content": c.prompt_text(render.render(c, row))}]
