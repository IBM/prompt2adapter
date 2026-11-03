#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Parse every page script, so a syntax error is caught before the page is opened.

    uv run --with esprima scripts/check_page.py

The page has no build step; esprima parses ECMAScript 2017, so syntax newer than that (such as ``??``)
fails here as it might in an older browser.
"""

import glob
import re
import sys
from pathlib import Path

import esprima

STATIC = Path(__file__).resolve().parents[1] / "src" / "prompt2adapter" / "serve" / "static"
failed = 0
for path in sorted(glob.glob(str(STATIC / "*.js"))) + [str(STATIC / "index.html")]:
    text = Path(path).read_text()
    blocks = re.findall(r"<script>(.*?)</script>", text, re.S) if path.endswith(".html") else [text]
    for block in blocks:
        try:
            esprima.parseScript(block)
        except esprima.Error as e:
            failed += 1
            print(f"{path}: {e}")
print(f"{'failed' if failed else 'ok'}: page scripts")
sys.exit(1 if failed else 0)
