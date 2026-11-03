# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The task contract: what the task is, in one file every later step reads.

A contract is YAML, for a classification task:

    name: answerability
    output_type: classification
    description: >-                    the user's words, shown to the teacher and the annotator
      ...
    input:
      fields: [messages]               what one row's input holds, by field name
      render: conversation             how a row is shown to a model: conversation | fields
    labels:                            the label set, in display order, each with its definition
      - name: answerable
        definition: ...
        key: a                         the annotation page key for this label; optional, see below
      - name: unanswerable
        ...
    instruction: ...                   the instruction every prompt carries, before the input
    adapter_output: label              what the trained adapter emits: label | json
    parameters: {temperature: 0.0, max_completion_tokens: 8}

Keys are all or nothing: every label has one, or none does. A label set too large for one key
each, such as a task with dozens of intents, leaves them out, and the annotation page offers a list to
choose from instead of single keys.

``validate`` checks the contract against itself and, given rows, the rows against it; the
response format the stages and the teacher constrain to is derived from the label set, so it
cannot disagree with it.
"""

import json
import string
from dataclasses import dataclass, field
from pathlib import Path

import yaml

OUTPUT_TYPES = ("classification",)
RENDERS = ("conversation", "fields")
ADAPTER_OUTPUTS = ("label", "json")
# Keys the annotation page binds besides the labels, so a label may not take one.
RESERVED_KEYS = set("nubkl") | {"arrowleft", "arrowright", "enter", "escape"}


class ContractError(ValueError):
    pass


@dataclass
class Label:
    name: str
    definition: str
    key: str


@dataclass
class Contract:
    name: str
    output_type: str
    description: str
    instruction: str
    labels: list
    input_fields: list
    render: str = "conversation"
    adapter_output: str = "label"
    parameters: dict = field(default_factory=lambda: {"temperature": 0.0, "max_completion_tokens": 8})
    # The label whose F1 is a headline beside accuracy and weighted F1: the rare label the task is
    # decided on (answerability's unanswerable, civil_comments' toxic), which weighted F1 and accuracy
    # wash out when it is a small share of test. None for a task with no such label.
    headline_label: str | None = None
    path: Path | None = None

    @property
    def label_names(self):
        return [label.name for label in self.labels]

    def response_format(self):
        """The JSON schema of the output, derived from the label set."""
        enum = {"type": "string", "enum": self.label_names}
        if self.adapter_output == "label":
            return enum
        return {"type": "object", "properties": {self.name: enum}, "required": [self.name],
                "additionalProperties": False}

    def label_block(self):
        """The label definitions as the teacher and annotator read them."""
        return "\n".join(f"{label.name}: {label.definition}" for label in self.labels)

    def prompt_text(self, rendered_input):
        """The single user message a prompted model receives, from the ``label`` prompt in
        configs/prompts/teacher.yaml: instruction, labels, then the input."""
        from prompt2adapter.stages.generation import prompts

        return prompts.label_prompt(self, rendered_input)

    def to_dict(self):
        return {
            "name": self.name,
            "output_type": self.output_type,
            "description": self.description,
            "input": {"fields": self.input_fields, "render": self.render},
            "labels": [{"name": l.name, "definition": l.definition, **({"key": l.key} if l.key else {})}
                       for l in self.labels],
            "instruction": self.instruction,
            "adapter_output": self.adapter_output,
            "parameters": self.parameters,
            **({"headline_label": self.headline_label} if self.headline_label else {}),
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, width=100, allow_unicode=True))
        self.path = path


def load(path):
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    try:
        contract = Contract(
            name=raw["name"],
            output_type=raw["output_type"],
            description=raw["description"].strip(),
            instruction=raw["instruction"].strip(),
            labels=[Label(l["name"], l["definition"].strip(), str(l.get("key", "")).lower())
                    for l in raw["labels"]],
            input_fields=list(raw["input"]["fields"]),
            render=raw["input"].get("render", "conversation"),
            adapter_output=raw.get("adapter_output", "label"),
            parameters=raw.get("parameters") or {"temperature": 0.0, "max_completion_tokens": 8},
            headline_label=raw.get("headline_label"),
            path=path,
        )
    except KeyError as missing:
        raise ContractError(f"{path}: missing {missing}") from None
    validate(contract)
    return contract


def validate(contract, rows=None):
    """Raise ContractError on the first problem; with rows, also check each row against it."""
    if contract.headline_label is not None and contract.headline_label not in contract.label_names:
        raise ContractError(f"headline_label {contract.headline_label!r} is not one of the labels")
    if contract.output_type not in OUTPUT_TYPES:
        raise ContractError(f"output_type {contract.output_type!r}: this version supports "
                            f"{', '.join(OUTPUT_TYPES)}")
    if contract.render not in RENDERS:
        raise ContractError(f"input.render {contract.render!r}: expected one of {', '.join(RENDERS)}")
    if contract.adapter_output not in ADAPTER_OUTPUTS:
        raise ContractError(f"adapter_output {contract.adapter_output!r}: expected one of "
                            f"{', '.join(ADAPTER_OUTPUTS)}")
    names = contract.label_names
    if len(names) < 2:
        raise ContractError("a classification contract needs at least two labels")
    if len(set(names)) != len(names):
        raise ContractError(f"labels repeat: {names}")
    allowed = set(string.ascii_lowercase + string.digits + "_")
    for name in names:
        if not name or set(name) - allowed:
            raise ContractError(f"label {name!r}: use lower case letters, digits and underscores")
    keys = [label.key for label in contract.labels]
    if any(keys) and not all(keys):
        raise ContractError("give every label a key, or none: "
                            f"{', '.join(l.name for l in contract.labels if not l.key)} have none")
    for label in contract.labels:
        if label.key and (len(label.key) != 1 or label.key in RESERVED_KEYS):
            raise ContractError(f"label {label.name!r} key {label.key!r}: one character, not one of "
                                f"{''.join(sorted(k for k in RESERVED_KEYS if len(k) == 1))}")
        if not label.definition:
            raise ContractError(f"label {label.name!r} has no definition")
    if all(keys) and len(set(keys)) != len(keys):
        raise ContractError(f"label keys repeat: {keys}")
    json.dumps(contract.response_format())
    if rows is not None:
        for i, row in enumerate(rows):
            missing = [f for f in contract.input_fields if f not in row]
            if missing:
                raise ContractError(f"row {i} ({row.get('id', '?')}): no field {', '.join(missing)}")
            if row.get("label") is not None and row["label"] not in names:
                raise ContractError(f"row {i} ({row.get('id', '?')}): label {row['label']!r} is not "
                                    f"in the label set {names}")
    return contract
