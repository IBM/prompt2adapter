# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Teacher models: label rows and write new inputs.

A teacher is a model id, a revision, and whether it thinks. The three on the shortlist and their
modes are the ones the dev comparison chose (docs/design.md).
Labeling runs on vLLM, offline, one model per process, so a job labels with one teacher and the
votes are joined afterwards; that keeps each teacher on one H200.

Every label records the teacher, its revision, its mode and the prompt version, so a batch can be
traced and removed (Components, Generator).
"""

import collections
import json
from dataclasses import dataclass

from prompt2adapter.pipeline import render
from prompt2adapter.stages.generation import prompts


def prompt_version():
    """The prompts config's version, recorded with every row and label."""
    return str(prompts.load()["version"])


@dataclass(frozen=True)
class Teacher:
    model: str
    thinking: bool
    license: str
    revision: str | None = None

    @property
    def slug(self):
        return self.model.replace("/", "__")


# The three teachers, all Apache 2.0, none thinking. Granite 4.2 30B thinks by default; with thinking
# off it labels about ten times faster and agrees with the other two nearly as often. Rows and votes
# record whether their teacher thought.
SHORTLIST = (
    Teacher("Qwen/Qwen3.8-27B", thinking=False, license="apache-2.0"),
    Teacher("google/gemma-4-31B-it", thinking=False, license="apache-2.0"),
    Teacher("ibm-granite/granite-4.2-30b", thinking=False, license="apache-2.0"),
)
BY_MODEL = {t.model: t for t in SHORTLIST}


def label_prompts(contract, rows):
    return [[{"role": "user", "content": contract.prompt_text(render.render(contract, r))}] for r in rows]


def label_rows(contract, rows, teacher, llm=None, samples=None, seed=0):
    """Label rows with one teacher. Returns one dict per row: the label, and ``samples`` extra
    labels at temperature 1.0 when asked. ``llm`` is a backend (``pipeline.backends``) holding the
    teacher, on vLLM or MLX."""
    sampling = prompts.load()["sampling"]
    if samples is None:
        samples = sampling["self_agreement"]["samples"]
    names = contract.label_names
    batch = label_prompts(contract, rows)
    labels = llm.choose(batch, names, thinking=teacher.thinking,
                        think_tokens=sampling["label"]["max_tokens_when_thinking"])
    sampled = (llm.sample_labels(batch, names, samples, seed=seed, temperature=sampling["self_agreement"]["temperature"])
               if samples else [[] for _ in rows])
    return [{"id": r["id"], "teacher": teacher.model, "revision": teacher.revision, "thinking": teacher.thinking,
             "prompt_version": prompt_version(), "label": lab, "samples": s}
            for r, lab, s in zip(rows, labels, sampled)]


def vote(votes_by_teacher):
    """Join per-teacher labels for one row: majority label, whether unanimous, and every vote.

    A tie (possible with an even number of teachers, or when one failed to parse) has no majority."""
    votes = {t: v["label"] for t, v in votes_by_teacher.items()}
    counts = collections.Counter(v for v in votes.values() if v is not None)
    if not counts:
        return {"label": None, "unanimous": False, "votes": votes}
    (top, n), *rest = counts.most_common()
    tie = bool(rest) and rest[0][1] == n
    return {"label": None if tie else top, "unanimous": len(counts) == 1 and None not in votes.values(),
            "votes": votes}


def join_votes(per_teacher_files):
    """Read one JSONL of labels per teacher and join them by row id."""
    by_id = collections.defaultdict(dict)
    for path in per_teacher_files:
        with open(path) as f:
            for line in f:
                v = json.loads(line)
                by_id[v["id"]][v["teacher"]] = v
    return {i: vote(v) for i, v in by_id.items()}


def generation_prompt(contract, seeds, target_label, style, difficulty, documents="", guidance=()):
    """Ask a teacher for one new input of the target label, shown seed examples. The text
    is the ``generate`` prompt in configs/prompts/teacher.yaml."""

    return prompts.generation_prompt(contract, seeds, target_label, style, difficulty, documents,
                                     render_row=lambda r: render.render(contract, r), guidance=guidance)
