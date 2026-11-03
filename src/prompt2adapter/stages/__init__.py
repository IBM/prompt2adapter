# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The training stages: turn exported rows into Parquet (``transform``), then train an adapter on them
(``train``); and the teachers' generation and the person's annotation, which the demo drives."""
