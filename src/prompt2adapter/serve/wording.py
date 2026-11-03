# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Wording suggestions on Describe the task: the header's teacher proposes clearer text for a field of
the task, or a rule that settles a sample it labeled differently from the label it was asked for.

Every suggestion is a proposal the person accepts, edits or dismisses on the page; nothing here
changes the flow. A field the person accepts records where its text came from (``wording`` in the
flow: ``{field: "teacher"}``), as the baseline prompt records its source, so a run says which of its
definitions a teacher drafted. Two cautions shape the prompts:

- The teachers later label with these definitions, so a teacher drafting them partly writes its own
  rules. The person's review of each proposal, and the blind sample check after it, are the guard.
- The recorded test sets (civil_comments, answerability) are labeled by their datasets, so a definition
  reworded away from the dataset's sense would move the labels a run trains on away from the test's.
  Each prompt asks the teacher to keep the meaning and change only the wording.

Fields: ``description``, ``instruction``, and ``definition:<label>`` for one label's definition.
"""

FIELDS = ("description", "instruction")


def _task_block(c):
    labels = "\n".join(f"- {l.name}: {l.definition}" for l in c.labels)
    return (f"Task description: {c.description}\n\nInstruction given before each input: {c.instruction}\n\n"
            f"Labels and their definitions:\n{labels}")


def field_text(c, field):
    """The current text of ``field``, or ValueError when there is no such field."""
    if field == "description":
        return c.description
    if field == "instruction":
        return c.instruction
    if field.startswith("definition:"):
        name = field.split(":", 1)[1]
        label = next((l for l in c.labels if l.name == name), None)
        if label is None:
            raise ValueError(f"no label {name!r}")
        return label.definition
    raise ValueError(f"field is description, instruction or definition:<label>, not {field!r}")


def rephrase_request(c, field):
    """The request that asks a teacher for clearer wording of one field, keeping its meaning."""
    current = field_text(c, field)
    if field == "description":
        what = "the task description, which tells the people and models writing training data what the task is"
    elif field == "instruction":
        what = "the instruction every prompt carries before the input"
    else:
        what = f"the definition of the label {field.split(':', 1)[1]!r}"
    extra = ""
    if field.startswith("definition:"):
        extra = ("\n- Say what separates this label from the others: name the nearest case that belongs to another label, "
                 "and why.\n- Keep it to two or three sentences.")
    return (f"You are helping someone write a classification task that several models will label. Rewrite {what} so it is "
            f"clearer and harder to misread.\n\n{_task_block(c)}\n\nThe text to rewrite:\n{current}\n\nRules:\n"
            f"- Keep the meaning exactly. Do not change which inputs belong to which label; only make the wording clearer.\n"
            f"- Use plain, precise words; no examples taken from any dataset.{extra}\n"
            f"- Write only the rewritten text, with no preamble, no quotation marks and no explanation.")


def rule_request(c, sample):
    """The request that asks a teacher for one rule that settles a sample it labeled differently from
    the label the writer was asked for. ``sample`` has the rendered input, ``target`` and ``label``."""
    return (f"A classification task is being written. A model wrote the input below to be labeled {sample['target']!r}, "
            f"then, labeling it blind, chose {sample['label']!r}. The definitions are probably unclear about inputs like "
            f"this one.\n\n{_task_block(c)}\n\nThe input:\n{sample['input']}\n\nWrite one short rule, one sentence, that a "
            f"labeler could apply to settle inputs like this one, and say which label it belongs under. Decide which label "
            f"the input should have by the task's intent; do not simply side with either label above. Answer in exactly "
            f"two lines:\nlabel: <one of {', '.join(c.label_names)}>\nrule: <the rule>")


def parse_rule(c, text):
    """``{label, rule}`` from a rule reply, or None when it does not name a label and a rule."""
    label = rule = None
    for line in (text or "").splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip().strip("\"'")
        if key == "label" and value in c.label_names:
            label = value
        elif key == "rule" and value:
            rule = value
    return {"label": label, "rule": rule} if label and rule else None


def clean(text):
    """A reply as a field's text: trimmed, without wrapping quotation marks or a leading heading."""
    text = (text or "").strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    lines = text.splitlines()
    if lines and lines[0].rstrip(":").lower() in ("rewritten text", "rewritten", "revised", "here is the rewritten text"):
        text = "\n".join(lines[1:]).strip()
    return text
