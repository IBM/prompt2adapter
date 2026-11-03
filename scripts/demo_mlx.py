#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The demo's flow on a laptop: the same steps and the same run files, with every model on MLX.

The demo server (docs/running.md) serves each model as a vLLM job on a GPU, or locally. This
script runs the same steps with the models loaded here, one at a time, through ``MlxBackend``
(teachers: Qwen3.8 27B, Gemma 4 31B and Granite 4.2 30B at 4 bits; the student's MLX build), and
writes an ordinary demo run, ``runs/<task>/demo_local_<n>/``, with the files the page reads
(``seeds.jsonl``, ``generated/round_<k>/``, ``review.json``, ``filtered.jsonl``, ``adapters.json``,
``predictions/test/``). It calls the server's own modules for everything but the model calls, so
the review modes, the filters, the validation fold and the scores are the demo's.

    P=env_mlx/bin/python
    $P scripts/demo_mlx.py new --flow civil_comments           # 1. describe the task: a run from a flow
    $P scripts/demo_mlx.py seeds RUN --file seeds.jsonl        # 2. add seeds (JSONL or CSV, as on the page)
    $P scripts/demo_mlx.py generate RUN --n 30 --mode problematic
    $P scripts/demo_mlx.py review RUN                          #    review waiting rows at the keyboard
    $P scripts/demo_mlx.py train RUN                           # 3. a LoRA on the student, through mlx-lm
    $P scripts/demo_mlx.py test RUN --file test.jsonl          # 4. the test set (or --recorded)
    $P scripts/demo_mlx.py evaluate RUN [--thinking]           #    prompted student and adapter, then the report
    $P scripts/demo_mlx.py compare RUN --text "..." [--teachers]   # 5. one instance, every system
    $P scripts/demo_mlx.py serve RUN                           #    the adapter as an OpenAI compatible API
    $P scripts/demo_mlx.py status RUN

RUN is ``runs/<task>/<run>`` or ``<task>/<run>``. What differs from the demo page:

- **One model at a time.** Each teacher is loaded, does all its work for a step (its share of the
  writes, then its votes on every new row and stale seed), and is unloaded; rows appear when the
  step ends, not one by one.
- **No constrained JSON.** vLLM constrains a write to the input's schema; mlx-lm has no such
  option, so a reply is parsed as the pipeline's offline writer parses it, and one that does not
  parse is kept as written and not used.
- **LoRA only**, trained with mlx-lm (``pipeline/mlx_train.py``) at learning rate 1e-5: at 1e-4,
  the CUDA rate, the 4 bit Granite 8B collapsed to one label.
- **Granite 4.2 30B does not think** (``serve/local.NO_THINKING``), as in the page's local mode.
- **No header teacher, no teacher drafted prompts, no recommendations, no certification.** The
  baseline prompt is the flow's or the task's (``serve/baseline.py``), as the page defaults to.
"""

import argparse
import collections
import contextlib
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("P2A_BACKEND", "mlx")

from prompt2adapter.pipeline import backends, bases, contract as contract_mod, render, runs  # noqa: E402
from prompt2adapter.serve import baseline as baseline_mod  # noqa: E402
from prompt2adapter.serve import flows as flows_mod  # noqa: E402
from prompt2adapter.serve import loop  # noqa: E402
from prompt2adapter.serve import review as review_mod  # noqa: E402
from prompt2adapter.serve import seeds as seeds_mod  # noqa: E402
from prompt2adapter.serve import testset as testset_mod  # noqa: E402
from prompt2adapter.stages.generation import teachers, writing  # noqa: E402
from prompt2adapter.stages.paths import REPO_ROOT  # noqa: E402

# As in the page's local mode (serve/local.NO_THINKING): Granite 4.2 30B writes and labels without
# thinking here, which was nearly all of a round's time on a laptop.
import dataclasses  # noqa: E402

from prompt2adapter.serve import local as local_mod  # noqa: E402

teachers.SHORTLIST = tuple(dataclasses.replace(t, thinking=False) if t.model in local_mod.NO_THINKING else t
                           for t in teachers.SHORTLIST)
teachers.BY_MODEL = {t.model: t for t in teachers.SHORTLIST}

DEFAULT_STUDENT = "granite-4.2-8b"
LEARNING_RATE = 1.0e-5
ADAPTER_KIND = "mlx_lora"
FLOWS_STATE = Path.home() / ".prompt2adapter" / "serve"
t0 = time.time()


def say(text):
    print(f"[{time.time() - t0:7.1f}s] {text}", flush=True)


# ──────────────────────────────────────────────────────────────────────────
# Models, one resident at a time
# ──────────────────────────────────────────────────────────────────────────

def require_local(model):
    """Refuse a model whose MLX build is not on disk, rather than let mlx-lm download it."""
    path = backends.mlx_path(model)
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(path, local_files_only=True)
    except Exception:  # noqa: BLE001 - any failure means not cached
        hint = (f"hf download {path}" if not path.startswith(backends.MLX_CONVERTED_DIR)
                else "env_mlx/bin/python scripts/convert_mlx.py")
        raise SystemExit(f"{model}: its MLX build {path} is not on disk; get it with: {hint}")
    return path


@contextlib.contextmanager
def loaded(model, adapter=None):
    require_local(model)
    started = time.time()
    llm = backends.MlxBackend(model, adapter=adapter)
    say(f"loaded {model}{' with ' + str(adapter) if adapter else ''} ({time.time() - started:.1f}s)")
    try:
        yield llm
    finally:
        import mlx.core as mx

        del llm
        backends._mlx_load.cache_clear()
        gc.collect()
        mx.clear_cache()


# ──────────────────────────────────────────────────────────────────────────
# A run
# ──────────────────────────────────────────────────────────────────────────

def run_arg(value):
    p = Path(value)
    if not p.is_absolute() and not p.parts[0] == "runs":
        p = REPO_ROOT / "runs" / p
    p = p if p.is_absolute() else REPO_ROOT / p
    if not (p / "demo.json").exists():
        raise SystemExit(f"{value}: not a demo run (no demo.json); make one with: demo_mlx.py new")
    return p


def contract(run):
    return contract_mod.load(run / "contract.yaml")


def student(run):
    model = loop.meta(run).get("student")
    found = next((b for b in bases.BASES.values() if b.model == model or b.name == model), None)
    return found or bases.BASES[DEFAULT_STUDENT]


def show_row(c, row):
    if c.render == "conversation":
        for m in row.get("messages") or []:
            if m["role"] == "documents":
                for i, d in enumerate(m.get("content") or []):
                    print(f"    [doc {i + 1}] {str(d)[:300]}")
            else:
                print(f"    {m['role']}: {m['content']}")
    else:
        for f in c.input_fields:
            print(f"    {f}: {row.get(f, '')}")


def cmd_new(a):
    flow_path = Path(a.flow)
    flow = (dict(__import__("yaml").safe_load(flow_path.read_text()), name=flow_path.stem) if flow_path.suffix == ".yaml"
            else flows_mod.load(FLOWS_STATE, a.flow))
    if a.student not in bases.BASES:
        raise SystemExit(f"no student {a.student}; one of {', '.join(sorted(bases.BASES))}")
    base = bases.BASES[a.student]
    if base.model not in backends.MLX_MODELS:
        raise SystemExit(f"{base.name} has no MLX build (pipeline/backends.MLX_MODELS)")
    from prompt2adapter.serve import samples

    # A laptop run is named demo_local_<n>, whatever mode this process is in.
    out = loop.create_run(flow, a.name or loop.next_name(samples.contract_of(flow).name, "local"), base.model)
    run = Path(out["path"])
    loop.set_meta(run, backend="mlx")
    say(f"run {run.relative_to(REPO_ROOT)}: {out['seeds']['kept']} seeds from the flow's examples, student {base.name}")
    for r in out.get("refused_examples") or []:
        say(f"  refused {r['where']}: {r['reason']}")
    return 0


def cmd_seeds(a):
    run, c = a.run, contract(a.run)
    if a.file:
        items = seeds_mod.parse_text(c, Path(a.file).read_text(), a.file)
        got = seeds_mod.add(run, c, items, "uploaded")
        say(f"added {len(got['added'])} seeds, refused {len(got['refused'])}")
        for r in got["refused"][:20]:
            print(f"  {r['where']}: {r['reason']}")
    if a.remove:
        seeds_mod.remove(run, a.remove)
        say(f"removed {a.remove}")
    kept = seeds_mod.kept(run, c)
    print(f"{len(kept)} seeds: {dict(collections.Counter(r['label'] for r in kept))}")
    if a.list:
        for r in kept:
            print(f"  {r['id']}  {r['label']}  {render.render(c, r)[:100]!r}")
    return 0


# ──────────────────────────────────────────────────────────────────────────
# Generate and annotate
# ──────────────────────────────────────────────────────────────────────────

def stale_seeds(run, c):
    sha, current = loop._contract_sha(run), loop.seed_votes(run)
    return [r for r in seeds_mod.kept(run, c)
            if not (r["id"] in current and current[r["id"]]["text_sha"] == seeds_mod.text_sha(c, r)
                    and current[r["id"]]["definition"] == sha)]


def save_seed_votes(run, c, todo, votes):
    sha, current = loop._contract_sha(run), loop.seed_votes(run)
    for r in todo:
        current[r["id"]] = {"id": r["id"], "text_sha": seeds_mod.text_sha(c, r), "definition": sha,
                            **teachers.vote(votes[r["id"]])}
    keep = {r["id"] for r in seeds_mod.load(run)}
    runs.write_jsonl(run / "seed_votes.jsonl", [v for i, v in sorted(current.items()) if i in keep])


def label_with(c, llm, t, rows):
    """One teacher's blind votes on ``rows``, as ``label_rows`` records them, with no samples."""
    return teachers.label_rows(c, rows, t, llm=llm, samples=0) if rows else []


def cmd_generate(a):
    run, c = a.run, contract(a.run)
    loop.check_open(run)
    if a.mode not in review_mod.MODES:
        raise SystemExit(f"no mode {a.mode}; one of {', '.join(review_mod.MODES)}")
    if not seeds_mod.kept(run, c):
        raise SystemExit("the run has no kept seeds; add some with: demo_mlx.py seeds RUN --file ...")
    shortlist = list(teachers.SHORTLIST)
    for t in shortlist:
        require_local(t.model)
    started = time.time()
    k = int(loop.meta(run).get("next_round", 1))
    rounds_meta = {**loop.meta(run).get("rounds", {}), str(k): {"mode": a.mode, "total": a.n, "started": time.time()}}
    loop.set_meta(run, next_round=k + 1, rounds=rounds_meta)
    where = writing.round_dir(run, k)
    where.mkdir(parents=True, exist_ok=True)
    cfg = writing.run_prompts(run)
    g = cfg["sampling"]["generate"]

    # Each teacher writes its share; the requests are the demo's (writing.write_requests).
    written = []
    for t, n in zip(shortlist, loop.shares(a.n, len(shortlist))):
        if not n:
            continue
        requests, guidance = writing.write_requests(run, c, t, n, a.seed, k)
        max_tokens = g["max_tokens"] + (g["extra_tokens_when_thinking"] if t.thinking else 0)
        with loaded(t.model) as llm:
            s = time.time()
            replies = llm.generate([[{"role": "user", "content": r["prompt"]}] for r in requests],
                                   temperature=g.get("temperature", 1.0), top_p=g.get("top_p", 0.95), max_tokens=max_tokens,
                                   thinking=t.thinking, seed=a.seed)
        recs = writing.written_records(c, t, requests, [r[0] for r in replies], k, guidance, "mlx", str(cfg["version"]))
        runs.write_jsonl(where / f"written.{t.slug}.jsonl", recs)
        written += recs
        say(f"{t.model} wrote {len(recs)}, {sum(r['parsed'] for r in recs)} usable ({time.time() - s:.0f}s"
            f"{', thinking' if t.thinking else ''})")
    rows = [r for r in written if r["parsed"]]

    # Every teacher votes on every usable row, and on the seeds whose votes are missing or stale.
    seeds_todo = stale_seeds(run, c)
    votes = collections.defaultdict(dict)
    for t in shortlist:
        with loaded(t.model) as llm:
            s = time.time()
            for v in label_with(c, llm, t, rows + seeds_todo):
                votes[v["id"]][t.model] = v
        say(f"{t.model} labeled {len(rows)} rows and {len(seeds_todo)} seeds ({time.time() - s:.0f}s)")
    for rec in rows:
        loop._record_votes(run, where, rec, [votes[rec["id"]][t.model] for t in shortlist], a.mode, k)
    if seeds_todo:
        save_seed_votes(run, c, seeds_todo, votes)
    joined = writing.join(run, k)
    (where / "stream.jsonl").unlink(missing_ok=True)
    report = loop.refresh_flags(run, c)
    loop.set_meta(run, votes_under=loop._contract_sha(run))
    loop.record_timing(run, f"round_{k}", started, len(shortlist), size=a.n, rows=joined["rows"], mode=a.mode,
                       backend="mlx")
    counts = review_mod.counts(run)
    say(f"round {k}: {joined['rows']} rows labeled by all three, {joined['unanimous']} unanimous; "
        f"filters flagged {dict(report['removed'])}; waiting {counts['pending']}, accepted {counts['accepted']}, "
        f"dropped {counts['dropped']}; {report['trains']} rows would train")
    print_agreement(run)
    return 0


def print_agreement(run):
    ag = loop.agreement(run)
    if not ag["rows"]:
        print("teachers against you: no rows you labeled have votes yet")
        return
    print(f"teachers against you, on {ag['rows']} rows you labeled ({ag['sources']}):")
    for who, s in ag["by"].items():
        print(f"  {who:32s} accuracy {s['accuracy']:5.1f}  headline F1 {s['headline_f1']:5.1f}  (n {s['n']})")


def cmd_review(a):
    run, c = a.run, contract(a.run)
    if a.act:
        rid, action, *label = a.act
        out = loop.act(run, rid, action, label=label[0] if label else None)
        say(f"{rid}: {out['row']['state']} {out['row'].get('label') or ''}")
        return 0
    keys = {l.key: l.name for l in c.labels if l.key}
    waiting = [r for r in review_mod.page_rows(run, c) if r["state"] == (a.state or "pending")]
    print(f"{len(waiting)} rows {a.state or 'waiting'}. g good (keep the majority), "
          + ", ".join(f"{k} {n}" for k, n in keys.items())
          + (", or type a label" if not keys else "") + ", x remove, s skip, q quit")
    for i, r in enumerate(waiting, 1):
        print(f"\n[{i}/{len(waiting)}] {r['id']}  majority {r['majority']}  votes "
              + ", ".join(f"{loop.short_model(m)}={v}" for m, v in (r["votes"] or {}).items())
              + (f"  flags {r['flags']}" if r["flags"] else ""))
        show_row(c, r)
        while True:
            ans = input("  > ").strip()
            if ans in ("q", ""):
                if ans == "q":
                    return 0
                continue
            try:
                if ans == "s":
                    break
                if ans == "g":
                    loop.act(run, r["id"], "good")
                elif ans == "x":
                    loop.act(run, r["id"], "remove")
                elif ans in keys or ans in c.label_names:
                    loop.act(run, r["id"], "relabel", label=keys.get(ans, ans))
                else:
                    print("  ?")
                    continue
                break
            except ValueError as e:
                print(f"  {e}")
    print(f"\n{review_mod.rebuild(run, c)} rows would train")
    return 0


# ──────────────────────────────────────────────────────────────────────────
# Train
# ──────────────────────────────────────────────────────────────────────────

def adapter_dir(run, base):
    from prompt2adapter.pipeline import mlx_train

    return mlx_train.leaf(run, contract(run).name, base) / "adapter"


def keep_version(run, base):
    """The adapter a new training replaces, kept as v<N> beside it, with its test predictions."""
    d = adapter_dir(run, base)
    if not (d / "adapters.safetensors").exists():
        return None
    versions = d.parent.parent / f"{ADAPTER_KIND}_versions"
    n = 1 + max([int(p.name[1:]) for p in versions.glob("v*") if p.name[1:].isdigit()] or [0])
    target = versions / f"v{n}"
    target.mkdir(parents=True)
    shutil.move(str(d), target / "adapter")
    for f in ("lora.yaml",):
        if (d.parent / f).exists():
            shutil.copy(d.parent / f, target / f)
    pred = run / "predictions" / "test" / f"{base.name}.{ADAPTER_KIND}.jsonl"
    if pred.exists():
        pred.rename(pred.with_name(f"{base.name}.{ADAPTER_KIND}@v{n}.jsonl"))
    return target


def record_adapter(run, base, path):
    file = run / "adapters.json"
    items = json.loads(file.read_text()) if file.exists() else []
    name = f"{base.name}.{ADAPTER_KIND}"
    items = [i for i in items if i.get("name") != name]
    items.append({"name": name, "base": base.name, "kind": ADAPTER_KIND, "path": str(Path(path).resolve()),
                  "prompt_format": "contract", "serving": "mlx"})
    file.write_text(json.dumps(items, indent=1))


def cmd_train(a):
    from prompt2adapter.pipeline import export, mlx_train

    run, c = a.run, contract(a.run)
    base = student(run)
    require_local(base.model)
    review_mod.rebuild(run, c)
    if export.main(["rows", "--run", str(run)]) != 0:
        return 1
    rows = runs.read_jsonl(run / "train" / "rows.jsonl")
    vpath = run / "train" / "validation.jsonl"
    validation = runs.read_jsonl(vpath) if vpath.exists() else None
    if len(rows) < a.batch_size:
        raise SystemExit(f"{len(rows)} training rows; generate or review more first (at least {a.batch_size})")
    kept = keep_version(run, base)
    if kept:
        say(f"the previous adapter is kept as {kept.relative_to(run)}")
    got = mlx_train.prepare(run, base, rows, c.name, epochs=a.epochs, batch_size=a.batch_size,
                            learning_rate=a.learning_rate, validation=validation)
    say(f"training {base.name} ({got['model']}): {got['train']} rows, validation {got['valid']}, {got['iters']} iterations")
    s = time.time()
    if mlx_train.train(run, base, c.name) != 0:
        return 1
    d = adapter_dir(run, base)
    # mlx-lm also saves the adapter at each epoch, about 400 MB each; the last is adapters.safetensors.
    for f in d.glob("*_adapters.safetensors"):
        f.unlink()
    record_adapter(run, base, d)
    say(f"trained in {time.time() - s:.0f}s: {d.relative_to(REPO_ROOT)}")
    return 0


# ──────────────────────────────────────────────────────────────────────────
# Evaluate and compare
# ──────────────────────────────────────────────────────────────────────────

def cmd_test(a):
    run, c = a.run, contract(a.run)
    if a.recorded:
        dirs = loop.split_dirs(c.name)
        if dirs is None:
            raise SystemExit(f"no recorded split with text for {c.name} here (data/{c.name}/full); copy it from the "
                             f"split script with --full-out, or pass --file")
        got = testset_mod.use_recorded(run, *dirs)
        say(f"added {got['added']} rows from the recorded split")
    if a.file:
        items = seeds_mod.parse_text(c, Path(a.file).read_text(), a.file)
        got = testset_mod.add_rows(run, items, "uploaded")
        say(f"added {len(got['added'])} test rows, refused {len(got['refused'])}")
        for r in got["refused"][:10]:
            print(f"  {r['where']}: {r['reason']}")
    print(json.dumps({k: v for k, v in testset_mod.summary(run).items() if k not in ("written",)}))
    return 0


def systems(run, base, thinking):
    out = [("prompt", False, None)]
    if thinking:
        out.append(("prompt_thinking", True, None))
    path = run / "adapters.json"
    for item in json.loads(path.read_text()) if path.exists() else []:
        if item.get("base") == base.name and item.get("serving") == "mlx":
            out.append((item["name"][len(base.name) + 1:], False, item["path"]))
    return out


def cmd_evaluate(a):
    from prompt2adapter.pipeline import predict, report
    from prompt2adapter.serve import evaluate

    run = a.run
    base = student(run)
    if not testset_mod.rows(run):
        raise SystemExit("the run has no test set; add one with: demo_mlx.py test RUN --file ... (or --recorded)")
    flagged = evaluate.mark_overlap(run)
    say(f"{len(testset_mod.rows(run))} test rows, {flagged} close to a training row or seed")
    for name, thinking, adapter in systems(run, base, a.thinking):
        if a.only and name not in a.only:
            continue
        s = time.time()
        args = ["--run", str(run), "--base", base.name, "--backend", "mlx", "--split", "test", "--name", name]
        args += (["--adapter", adapter, "--prompt-format", "contract"] if adapter
                 else ["--prompt-format", "baseline"] + (["--thinking"] if thinking else []))
        predict.main(args)
        say(f"{name} scored ({time.time() - s:.0f}s)")
    report.main(["--run", str(run)])
    return 0


def instance(run, c, a):
    if a.text:
        if c.render == "conversation":
            return {"id": "typed", "messages": [{"role": "user", "content": a.text}, {"role": "documents", "content": []}]}
        return {"id": "typed", c.input_fields[0]: a.text}
    pool = {r["id"]: r for r in testset_mod.rows(run) + seeds_mod.kept(run, c) + review_mod.training_source(run, c)}
    if a.id not in pool:
        raise SystemExit(f"no row {a.id} in the run's test set, seeds or training rows")
    return pool[a.id]


def cmd_compare(a):
    run, c = a.run, contract(a.run)
    base = student(run)
    row = instance(run, c, a)
    show_row(c, row)
    if row.get("label"):
        print(f"  gold: {row['label']}")
    prompt = baseline_mod.load(run, c)
    contract_messages = [{"role": "user", "content": c.prompt_text(render.render(c, row))}]
    results = []
    with loaded(base.model) as llm:
        for thinking in ([False, True] if a.thinking else [False]):
            label = llm.choose([baseline_mod.messages(c, row, prompt)], c.label_names, thinking=thinking,
                               template_kwargs=base.template_kwargs)[0]
            results.append((f"{base.name} prompted, thinking {'on' if thinking else 'off'}", label, llm.last_usage[0]))
    for name, _, adapter in systems(run, base, False)[1:]:
        with loaded(base.model, adapter=adapter) as llm:
            label = llm.choose([contract_messages], c.label_names, template_kwargs=base.template_kwargs)[0]
            results.append((f"{base.name} + {name}", label, llm.last_usage[0]))
    if a.teachers:
        for t in teachers.SHORTLIST:
            with loaded(t.model) as llm:
                v = label_with(c, llm, t, [row])[0]
                results.append((f"teacher {loop.short_model(t.model)}", v["label"], llm.last_usage[0]))
    print()
    for who, label, u in results:
        mark = "" if not row.get("label") else ("  right" if label == row["label"] else "  wrong")
        print(f"  {who:40s} {str(label):16s} {u['completion_tokens']:5d} tokens {u['seconds']:6.2f}s{mark}")
    return 0


def cmd_serve(a):
    base = student(a.run)
    d = adapter_dir(a.run, base)
    if not (d / "adapters.safetensors").exists():
        raise SystemExit(f"no adapter at {d}; train one first")
    model = json.loads((d / "adapter_config.json").read_text())["model"]
    say(f"serving {model} with {d.relative_to(REPO_ROOT)} on http://127.0.0.1:{a.port}/v1; Ctrl-C to stop")
    os.execv(str(Path(sys.executable).parent / "mlx_lm.server"),
             ["mlx_lm.server", "--model", model, "--adapter-path", str(d), "--host", "127.0.0.1", "--port", str(a.port),
              "--temp", "0", "--max-tokens", "8", "--chat-template-args", json.dumps(base.template_kwargs or {"enable_thinking": False})])


def cmd_status(a):
    s = loop.summary(a.run)
    print(json.dumps({"run": str(a.run.relative_to(REPO_ROOT)), "student": student(a.run).name, "seeds": s["seeds"],
                      "rows": {k: v for k, v in s["rows"].items() if v}, "rounds": s["rounds_done"],
                      "trains": s["trains"], "test": {k: s["test"][k] for k in ("rows", "labels", "frozen")},
                      "adapters": [i["name"] for i in json.loads((a.run / "adapters.json").read_text())]
                      if (a.run / "adapters.json").exists() else []}, indent=1))
    print_agreement(a.run)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("new", help="a run from a flow (demo/flows/<name>.yaml, a saved flow, or a YAML path)")
    p.add_argument("--flow", required=True)
    p.add_argument("--student", default=DEFAULT_STUDENT)
    p.add_argument("--name", help="demo_<something>; default the next free demo_local_<n>")
    p.set_defaults(fn=cmd_new)
    p = sub.add_parser("seeds", help="add seeds from a file, or list them")
    p.add_argument("run", type=run_arg)
    p.add_argument("--file")
    p.add_argument("--remove")
    p.add_argument("--list", action="store_true")
    p.set_defaults(fn=cmd_seeds)
    p = sub.add_parser("generate", help="the three teachers write rows from the seeds and label them")
    p.add_argument("run", type=run_arg)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--mode", default="problematic", help=f"one of {', '.join(review_mod.MODES)}")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("review", help="review rows at the keyboard, or act on one with --act ID ACTION [LABEL]")
    p.add_argument("run", type=run_arg)
    p.add_argument("--state", help="which rows: pending (default), accepted, dropped")
    p.add_argument("--act", nargs="+", metavar="ARG")
    p.set_defaults(fn=cmd_review)
    p = sub.add_parser("train", help="a LoRA on the student through mlx-lm")
    p.add_argument("run", type=run_arg)
    p.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    p.add_argument("--epochs", type=float, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("test", help="the test set: an upload, or the task's recorded split")
    p.add_argument("run", type=run_arg)
    p.add_argument("--file")
    p.add_argument("--recorded", action="store_true")
    p.set_defaults(fn=cmd_test)
    p = sub.add_parser("evaluate", help="score the prompted student and each adapter on test, then the report")
    p.add_argument("run", type=run_arg)
    p.add_argument("--thinking", action="store_true", help="also the prompted student with thinking on (slow)")
    p.add_argument("--only", nargs="+", help="only these systems: prompt, prompt_thinking, mlx_lora")
    p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("compare", help="one instance through every system")
    p.add_argument("run", type=run_arg)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--id")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--teachers", action="store_true")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("serve", help="the student with its adapter as an OpenAI compatible API")
    p.add_argument("run", type=run_arg)
    p.add_argument("--port", type=int, default=8080)
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("status", help="where the run stands")
    p.add_argument("run", type=run_arg)
    p.set_defaults(fn=cmd_status)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
