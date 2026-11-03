# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Which columns trl's SFTTrainer emits, on either side of the trl 1.8 change.

Through trl 1.7 SFTTrainer emitted a ``completion_mask`` column and the collator derived ``labels``
from it; from 1.8 it emits ``labels`` directly and no ``completion_mask``.
"""


def mask_columns(data_table):
    """The columns to hand the data collator."""
    if "labels" in data_table.column_names:
        return ["input_ids", "labels"]
    return ["input_ids", "completion_mask"]


def has_completion(data_table):
    """Per row: whether anything is left to supervise after truncation."""
    if "labels" in data_table.column_names:
        return [any(t != -100 for t in row) for row in data_table["labels"].to_pylist()]
    masks = data_table["completion_mask"].to_numpy()
    return [m.max().item() > 0 for m in masks]
