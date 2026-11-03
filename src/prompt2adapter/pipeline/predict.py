# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Predict labels on a split: the prompted base model or a trained adapter.

Both read the same prompt, ``contract.prompt_text`` over the rendered input, the one the adapter
was trained on, and both constrain the output to the labels, so the two differ only in the
weights. The base runs without thinking by default; with ``--thinking`` it reasons first and the label is parsed from the end of its reply, the stronger
prompted baseline, reported as ``prompt_thinking``.

    python -m prompt2adapter.pipeline.predict --run RUN --base granite-4.2-8b [--split test]
    python -m prompt2adapter.pipeline.predict --run RUN --base granite-4.2-8b --adapter PATH --name lora
    python -m prompt2adapter.pipeline.predict --run RUN --base granite-4.2-8b --backend mlx \
        --adapter RUN/train/<task>/granite-4.2-8b/mlx_lora/adapter --name mlx_lora

On MLX the base is its MLX build (``backends.MLX_MODELS``), and an adapter is one ``mlx_train``
trained against that build; a CUDA checkpoint does not load there, nor an MLX adapter on vLLM.

Writes ``<run>/predictions/<split>/<base>.<name>.jsonl``, where name is ``prompt`` without an adapter,
and beside it ``<base>.<name>.pass.json``: the whole pass's wall seconds and concurrency, for
throughput. Each row records its tokens, seconds, stop reason (``finish_reason``), and every label's
probability (``label_probs``; None with thinking, ``probs_source`` says why).

``--out-dir`` writes under another directory of the run's predictions, such as ``test/v2``, so a
rerun with more fields never replaces an earlier file. ``--prompt-format baseline`` sends the prompt
the person chose for the run's prompted baseline (``serve/baseline.py``); the default, ``contract``,
is the prompt adapters trained here see.
"""

import argparse
import json

from prompt2adapter.pipeline import bases as bases_mod
from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render, runs, score


PROMPT_FORMATS = ("contract", "baseline")


def prompts_for(c, rows, prompt_format="contract", run=None):
    if prompt_format == "baseline":
        # The prompted baseline's prompt the person chose for the run (serve/baseline.py).
        from prompt2adapter.serve import baseline

        prompt = baseline.load(run, c)
        return [baseline.messages(c, r, prompt) for r in rows]
    return [[{"role": "user", "content": c.prompt_text(render.render(c, r))}] for r in rows]


def predict(c, rows, base, adapter=None, thinking=False, think_tokens=8192, backend="vllm", prompt_format="contract",
            with_usage=False, run=None):
    """{row id: label}; with ``with_usage``, also {row id: per row records} and the pass record."""
    from prompt2adapter.pipeline import backends

    llm = backends.get(backend, base.load_path if backend == "vllm" else base.model, adapter=adapter)
    prompts = prompts_for(c, rows, prompt_format, run)
    labels = llm.choose(prompts, c.label_names, thinking=thinking, think_tokens=think_tokens,
                        template_kwargs=base.template_kwargs)
    preds = {r["id"]: label for r, label in zip(rows, labels)}
    if not with_usage:
        return preds
    used = getattr(llm, "last_usage", None) or []
    per_row = {r["id"]: u for r, u in zip(rows, used)} if len(used) == len(rows) else {}
    return preds, per_row, getattr(llm, "last_pass", None) or {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=runs.run_dir)
    ap.add_argument("--base", required=True, choices=sorted(bases_mod.BASES))
    ap.add_argument("--split", default="test", choices=("test", "dev"))
    ap.add_argument("--adapter", help="a trained adapter's directory; omit for the prompted baseline")
    ap.add_argument("--name", help="what to call the predictions; default prompt, or the adapter kind")
    ap.add_argument("--thinking", action="store_true", help="let the base reason before its label")
    ap.add_argument("--backend", choices=("vllm", "mlx", "transformers"),
                    help="where the model runs; default P2A_BACKEND or vllm (an aLoRA adapter goes to transformers)")
    ap.add_argument("--prompt-format", choices=PROMPT_FORMATS, default="contract",
                    help="contract (this pipeline's prompt), or baseline (the prompt chosen for the run's prompted baseline, baseline_prompt.json)")
    ap.add_argument("--out-dir", help="write under predictions/<this> instead of predictions/<split>, e.g. test/v2")
    a = ap.parse_args(argv)
    c = contract_mod.load(a.run / "contract.yaml")
    base = bases_mod.BASES[a.base]
    rows = runs.read_jsonl(a.run / "splits" / f"{a.split}.jsonl")
    from prompt2adapter.pipeline import backends

    preds, used, pass_ = predict(c, rows, base, adapter=a.adapter, thinking=a.thinking,
                                 backend=a.backend or backends.backend_name(), prompt_format=a.prompt_format,
                                 with_usage=True, run=a.run)
    name = a.name or ("adapter" if a.adapter else "prompt_thinking" if a.thinking else "prompt")
    out = a.run / "predictions" / (a.out_dir or a.split) / f"{base.name}.{name}.jsonl"
    # prompt_tokens, completion_tokens (thinking included) and seconds per row: what one decision
    # costs, for comparing an adapter's few output tokens with a thinking baseline's many.
    empty = {"prompt_tokens": None, "completion_tokens": None, "seconds": None, "seconds_source": None}
    runs.write_jsonl(out, [{"id": i, "prediction": p, "base": base.name, "name": name, "adapter": a.adapter,
                            "prompt_format": a.prompt_format, "thinking": a.thinking,
                            "backend": a.backend or backends.backend_name(), **used.get(i, empty)}
                           for i, p in preds.items()])
    import socket

    extra = {}
    if a.prompt_format == "baseline":
        from prompt2adapter.serve import baseline

        extra["baseline_prompt"] = baseline.load(a.run, c)
    runs.write_json(out.with_suffix(".pass.json"), {**pass_, "gpus": 1, "host": socket.gethostname(), **extra})
    from prompt2adapter.pipeline import metrics

    records = [{"id": i, "prediction": p, **used.get(i, {})} for i, p in preds.items()]
    print(json.dumps({"path": str(out), **score.score(rows, preds, c.label_names), **score.cost(used.values()),
                      **metrics.summary(rows, records, c.label_names, {**pass_, "gpus": 1})}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
