# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""prompt2adapter: from a task description and a few examples to trained, measured adapters.

Nothing is imported here, so importing the package pulls in neither torch nor transformers.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("prompt2adapter")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"
