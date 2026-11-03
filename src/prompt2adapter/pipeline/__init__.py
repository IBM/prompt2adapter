# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The pipeline: from a task description and a few labeled examples to trained adapters and a report
(docs/design.md).

A run lives in one directory, ``runs/<task>/<run>/``, which every step reads from and writes to:

    contract.yaml          the task contract, confirmed by the user
    splits/                test, dev and seed rows
    baseline/              the prompted base model on test
    generated.jsonl        teacher-written rows with every teacher's vote
    filtered.jsonl         what survives the filters, with a count per filter
    annotate/<task>/       the three annotation tasks (definition, review, certify): each batch's
                           rows and page, and the person's answers
    train/                 the training rows, and the stage configs written for each kind
    report.md              adapters against the baseline on test

The steps are modules here, each a function over the run directory, so a step can be rerun alone.
"""
