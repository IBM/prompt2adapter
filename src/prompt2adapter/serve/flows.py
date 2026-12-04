# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Example flows for the demo's first step, "Describe the task".

A flow is one YAML file: a title and summary, the task contract (the same fields as
``tasks/<task>/contract.yaml``), and a few labeled example rows. The page lists the flows; a
person picks one, edits it, and saves it under a new name.

Two directories, read in this order:

- ``demo/flows/``, the flows that ship with the repository (``builtin: true``), which the
  page never overwrites;
- ``<state>/flows/``, the person's own saved flows, outside the repository, so saving from the
  page does not change the checkout.

A saved flow whose name matches a shipped one is listed in its place, so a person can start from a
shipped flow, change it and keep their version without editing the repository. To ship a flow,
copy it from the state directory into ``demo/flows/`` and set ``builtin: true``.
"""

import re
from pathlib import Path

import yaml

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.stages.paths import REPO_ROOT

# The demo's assets live under demo/: these flows, and the test sets to upload (demo/test_sets/).
BUILTIN = REPO_ROOT / "demo" / "flows"
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class FlowError(ValueError):
    pass


def _dirs(state):
    return [("builtin", BUILTIN), ("saved", Path(state) / "flows")]


def _read(path):
    flow = yaml.safe_load(path.read_text()) or {}
    flow["name"] = path.stem
    return flow


def list_flows(state):
    """Every flow, saved ones in place of shipped ones of the same name, shipped first."""
    found = {}
    for origin, d in _dirs(state):
        for path in sorted(d.glob("*.yaml")) if d.exists() else ():
            flow = _read(path)
            found[path.stem] = {"name": path.stem, "title": flow.get("title", path.stem),
                                "summary": flow.get("summary", ""), "origin": origin,
                                "task": (flow.get("contract") or {}).get("name"),
                                "examples": len(flow.get("examples") or []),
                                "order": flow.get("order", 1000)}
    # Shipped flows first, in their own order (toxic comments leads, as in the paper), then by title.
    return sorted(found.values(), key=lambda f: (f["origin"] != "builtin", f["order"], f["title"].lower()))


def load(state, name):
    if not NAME.match(name):
        raise FlowError(f"no flow named {name!r}")
    for origin, d in reversed(_dirs(state)):
        path = d / f"{name}.yaml"
        if path.exists():
            return {**_read(path), "origin": origin}
    raise FlowError(f"no flow named {name!r}")


def check(flow):
    """The problems with a flow, as a list of strings; empty when it is usable."""
    problems = []
    raw = flow.get("contract")
    if not isinstance(raw, dict):
        return ["the flow has no contract"]
    try:
        c = contract_mod.Contract(
            name=raw["name"], output_type=raw.get("output_type", "classification"),
            description=str(raw.get("description", "")).strip(), instruction=str(raw.get("instruction", "")).strip(),
            labels=[contract_mod.Label(l["name"], str(l.get("definition", "")).strip(), str(l.get("key", "")).lower())
                    for l in raw.get("labels") or []],
            input_fields=list((raw.get("input") or {}).get("fields") or ["messages"]),
            render=(raw.get("input") or {}).get("render", "conversation"),
            adapter_output=raw.get("adapter_output", "label"))
        contract_mod.validate(c, flow.get("examples") or [])
    except KeyError as missing:
        problems.append(f"the contract is missing {missing}")
    except contract_mod.ContractError as e:
        problems.append(str(e))
    if not (str(raw.get("description", "")).strip() and str(raw.get("instruction", "")).strip()):
        problems.append("the contract needs a description and an instruction")
    return problems


def save(state, name, flow):
    """Write a flow to the person's saved flows. Refuses an invalid flow or name."""
    if not NAME.match(name or ""):
        raise FlowError("a name is lower case letters, digits, '-' and '_', starting with a letter or digit")
    problems = check(flow)
    if problems:
        raise FlowError("; ".join(problems))
    # ``wording``: which fields of the contract a teacher drafted and the person accepted (serve/wording.py).
    keep = {k: flow[k] for k in ("title", "summary", "source", "contract", "examples", "baseline_prompt", "wording") if k in flow}
    keep["builtin"] = False
    d = Path(state) / "flows"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.yaml"
    path.write_text(yaml.safe_dump(keep, sort_keys=False, width=100, allow_unicode=True))
    return {"name": name, "path": str(path)}
