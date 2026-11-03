#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Ask an adapter served by scripts/serve_mlx_adapter.sh for the label of one input.

Builds the prompt the adapter was trained on (``contract.prompt_text`` over the rendered input)
from the run's contract, sends it, and prints the reply. For a ``fields`` contract the text is the
first input field; for a ``conversation`` contract it is one user turn with no documents.

    env_mlx/bin/python scripts/ask_mlx_adapter.py runs/civil_comments/demo_local_1 "You are an idiot."
    env_mlx/bin/python scripts/ask_mlx_adapter.py RUN TEXT --port 8080
"""

import argparse
import json
import urllib.request
from pathlib import Path

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("text")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    c = contract_mod.load(a.run / "contract.yaml")
    if c.render == "conversation":
        row = {"id": "ask", "messages": [{"role": "user", "content": a.text}, {"role": "documents", "content": []}]}
    else:
        row = {"id": "ask", c.input_fields[0]: a.text}
    body = {"messages": [{"role": "user", "content": c.prompt_text(render.render(c, row))}],
            "max_tokens": 8, "temperature": 0}
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        reply = json.load(r)["choices"][0]["message"]["content"].strip()
    print(json.dumps({"label": reply, "labels": c.label_names}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
