# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Where the project's files live.

``ROOT`` is the working tree the demo reads and writes: ``configs/``, ``data/``, ``demo/``,
``tasks/``, ``runs/`` and ``logs/``. It is ``P2A_HOME`` when set, else the source checkout this
package was installed from in editable mode (``pip install -e .``), which is how the README installs
it. Relative paths in a stage config resolve against it.
"""

import os
from pathlib import Path

# This file is src/prompt2adapter/stages/paths.py, so the checkout is three directories above it.
_CHECKOUT = Path(__file__).resolve().parents[3]

ROOT = Path(os.environ.get("P2A_HOME") or _CHECKOUT).resolve()
REPO_ROOT = ROOT
