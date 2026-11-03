# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""How one row's input is shown to a model and to an annotator, per the contract's ``input.render``.

``conversation``: the row has ``messages``, a list of {role, content} with an optional
``documents`` message whose content is a list of passages. Shown as the documents, numbered, then
the conversation.

``fields``: each field in ``input.fields`` is shown as ``Name: value``, in order.

The same text goes to the teacher, the prompted baseline and the annotation page, so the three see
one input.
"""

import re


def _title(field):
    return field.replace("_", " ").capitalize()


def documents_of(row):
    for message in row.get("messages", []):
        if message["role"] == "documents":
            return list(message["content"] or [])
    return []


def turns_of(row):
    return [m for m in row.get("messages", []) if m["role"] != "documents"]


def render(contract, row):
    if contract.render == "conversation":
        from prompt2adapter.stages.generation import prompts

        return prompts.render_conversation(row)
    return "\n\n".join(f"{_title(f)}: {row[f]}" for f in contract.input_fields)


def parse_label(text, labels):
    """The last label word in a reply, after any thinking; a longer label wins where one contains
    another (``not_relevant`` over ``relevant``). None if no label appears."""
    text = re.sub(r"(?s).*</think>", "", text or "")
    hits = []
    for label in sorted(labels, key=len, reverse=True):
        for m in re.finditer(rf"(?<![\w]){re.escape(label)}(?![\w])", text):
            if not any(s <= m.start() < e for s, e, _ in hits):
                hits.append((m.start(), m.end(), label))
    return max(hits)[2] if hits else None
