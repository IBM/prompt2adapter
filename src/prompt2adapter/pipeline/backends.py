# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Where models run: vLLM on a CUDA GPU, or MLX on an Apple M series laptop.

The steps that call a model (teachers writing and labeling inputs, the prompted baseline, an
adapter's predictions) go through ``Backend``, which has three methods:

    generate(prompts, temperature, top_p, max_tokens, thinking, seed, n=1)  free text, n samples each
    choose(prompts, labels, thinking)                                         the most likely label
    sample_labels(prompts, labels, n, seed)                                   n labels at temperature 1

``prompts`` are chat message lists. ``choose`` is how a label is constrained to the label set. On
vLLM it is structured output (``choice``), which is greedy decoding restricted to the labels'
token sequences. On MLX it scores each label's tokens after the prompt and takes the highest total
log probability, and ``sample_labels`` draws from the labels' normalized probabilities. The two
agree on the label wherever greedy decoding of the first differing token picks the label with the
higher total, which holds for single token labels and is checked on dev for the rest.

After ``choose``, ``last_usage`` holds one record per prompt: prompt and completion tokens, seconds,
the stop reason (``finish_reason``: stop or length), the probability of every label (``label_probs``,
normalized over the label set, or None where it cannot be read), and how it was read
(``probs_source``). ``last_pass`` holds the whole call's wall seconds and its concurrency, for
throughput.

The backend is chosen by ``backend: vllm | mlx`` in a stage config, or ``P2A_BACKEND``; vLLM is the
default. On MLX a model id is mapped to its MLX build by ``MLX_MODELS``: IBM's official MLX builds
for Granite, and conversions this repository makes for models without one
(``scripts/convert_mlx.py``), at the revisions recorded there.
"""

import json
import os
import random as _random
from functools import lru_cache

# The MLX build each model runs as on a laptop, at 4 bits, the size the teacher investigation
# planned for 32 GB of unified memory. Granite: IBM's builds on Hugging Face. Qwen3.8 and Gemma 4
# have no official MLX build; scripts/convert_mlx.py makes ours from the official weights at the
# pinned revision, into MLX_CONVERTED_DIR, and these names resolve there.
MLX_MODELS = {
    "ibm-granite/granite-4.2-30b": "ibm-granite/granite-4.2-30b-q4-mlx",
    "ibm-granite/granite-4.2-8b": "ibm-granite/granite-4.2-8b-q4-mlx",
    "ibm-granite/granite-4.2-3b": "ibm-granite/granite-4.2-3b-q4-mlx",
    "Qwen/Qwen3.8-27B": "converted:Qwen3.8-27B-q4",
    "google/gemma-4-31B-it": "converted:gemma-4-31B-it-q4",
}
MLX_CONVERTED_DIR = os.environ.get("P2A_MLX_MODELS", os.path.expanduser("~/.cache/prompt2adapter/mlx"))


def backend_name(cfg=None):
    return (cfg or {}).get("backend") or os.environ.get("P2A_BACKEND") or "vllm"


def model_sampling(model, path=None):
    """A model's own recommended sampling settings, from its generation_config.json: in its MLX build's
    directory, else in its cached Hugging Face snapshot. {} when it has none. vLLM reads the same file
    itself; this is for MLX, whose mlx-lm does not."""
    import json
    from pathlib import Path as _Path

    candidates = []
    if path and os.path.isdir(path):
        candidates.append(_Path(path) / "generation_config.json")
    if model:
        from huggingface_hub import constants

        snaps = _Path(constants.HF_HUB_CACHE) / f"models--{model.replace('/', '--')}" / "snapshots"
        candidates += sorted(snaps.glob("*/generation_config.json"), key=lambda p: p.stat().st_mtime, reverse=True) if snaps.exists() else []
    for f in candidates:
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        return {k: d[k] for k in ("temperature", "top_p", "top_k", "min_p") if d.get(k) is not None}
    return {}


def mlx_path(model):
    """Where an MLX build of ``model`` loads from: a Hugging Face repo id or a local directory."""
    target = MLX_MODELS.get(model, model)
    if target.startswith("converted:"):
        return os.path.join(MLX_CONVERTED_DIR, target.split(":", 1)[1])
    return target


def is_alora(adapter):
    """Whether ``adapter`` is an activated LoRA (adapter_config.json names invocation tokens)."""
    if not adapter:
        return False
    try:
        with open(os.path.join(adapter, "adapter_config.json")) as f:
            return bool(json.load(f).get("alora_invocation_tokens"))
    except OSError:
        return False


def normalized(logps):
    """{label: total log probability} as probabilities over the label set."""
    import math

    if not logps:
        return None
    top = max(logps.values())
    weights = {l: math.exp(v - top) for l, v in logps.items()}
    total = sum(weights.values())
    return {l: round(w / total, 6) for l, w in weights.items()}


def get(name, model, revision=None, adapter=None, max_model_len=16384):
    # vLLM 0.32 refuses an activated LoRA ("vLLM does not support Activated LoRA (aLoRA)"), so one is
    # served through transformers and PEFT, which apply it from its invocation tokens.
    if name == "vllm" and is_alora(adapter):
        return TransformersBackend(model, adapter=adapter)
    if name == "vllm":
        return VllmBackend(model, revision=revision, adapter=adapter, max_model_len=max_model_len)
    if name == "mlx":
        return MlxBackend(model, adapter=adapter)
    if name == "transformers":
        return TransformersBackend(model, adapter=adapter)
    raise ValueError(f"backend {name!r}: expected vllm, mlx or transformers")


# ──────────────────────────────────────────────────────────────────────────
# transformers, for adapters vLLM cannot serve
# ──────────────────────────────────────────────────────────────────────────

def safetensors_keys(path):
    """The tensor names of a .safetensors file, read from its JSON header. No framework is imported:
    opening the file with ``safe_open(framework="pt")`` imports torch, which the demo server, on a
    login node, must never load (a login node kills a process that does)."""
    import struct

    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    return [k for k in header if k != "__metadata__"]


class TransformersBackend:
    """A model in transformers with a PEFT adapter, for what vLLM cannot serve: an activated LoRA.

    Only ``choose`` without thinking, which is how an adapter is scored: each label's log probability
    after the prompt, the highest wins, as the MLX backend does. One prompt at a time, so each row's
    seconds are its own, and slower than vLLM by about the batch size."""

    def __init__(self, model, adapter=None):
        import peft
        import torch
        import transformers

        self.tokenizer = transformers.PreTrainedTokenizerFast.from_pretrained(model)
        base = transformers.AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
        self.model = peft.PeftModel.from_pretrained(base, adapter) if adapter else base
        self.model.eval()
        self.last_usage = []

    def _ids(self, prompt, template_kwargs=None):
        kwargs = {**(template_kwargs or {}), "enable_thinking": False}
        return self.tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True, **kwargs)

    def label_logprobs(self, ids, labels):
        """Total log probability of each label's tokens after the prompt ``ids``."""
        import torch

        out = {}
        for label in labels:
            tokens = self.tokenizer.encode(label, add_special_tokens=False)
            with torch.no_grad():
                logits = self.model(input_ids=torch.tensor([list(ids) + tokens], device="cuda")).logits[0].float()
            logp = torch.log_softmax(logits, dim=-1)
            out[label] = sum(logp[len(ids) - 1 + i, t].item() for i, t in enumerate(tokens))
        return out

    def choose(self, prompts, labels, thinking=False, think_tokens=4096, template_kwargs=None):
        import time

        if thinking:
            raise ValueError("the transformers backend scores labels without thinking")
        result, self.last_usage = [], []
        pass_started = time.monotonic()
        total = len(prompts)

        def clock(x):
            return "?" if x is None else f"{int(x // 60):02d}:{int(x % 60):02d}"

        for n, p in enumerate(prompts):
            # A progress line in vLLM's form, so the demo's Evaluate step shows how far a transformers
            # job is (serve/evaluate.progress reads the last one in the log).
            if n % 25 == 0:
                elapsed = time.monotonic() - pass_started
                print(f"Processed prompts: {round(100 * n / total)}%| | {n}/{total} "
                      f"[{clock(elapsed)}<{clock(elapsed / n * (total - n) if n else None)}]", flush=True)
            started = time.monotonic()
            ids = self._ids(p, template_kwargs)
            if not isinstance(ids, list):
                ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
            scores = self.label_logprobs(ids, labels)
            best = max(scores, key=scores.get)
            result.append(best)
            self.last_usage.append({"prompt_tokens": len(ids),
                                    "completion_tokens": len(self.tokenizer.encode(best, add_special_tokens=False)),
                                    "seconds": round(time.monotonic() - started, 4), "seconds_source": "request",
                                    "finish_reason": "stop", "label_probs": normalized(scores),
                                    "probs_source": "label_scores"})
        print(f"Processed prompts: 100%| | {total}/{total} [{clock(time.monotonic() - pass_started)}<00:00]", flush=True)
        self.last_pass = {"wall_seconds": round(time.monotonic() - pass_started, 3), "concurrency": 1,
                          "rows": len(prompts), "engine": "transformers"}
        return result


# ──────────────────────────────────────────────────────────────────────────
# vLLM
# ──────────────────────────────────────────────────────────────────────────

# Engine settings for a backend serving an adapter. With CUDA graphs on, a LoRA scoring pass at 1,024
# concurrent requests and nearly all of the KV cache in use can crash with "CUDA error: an illegal
# memory access". The fault is intermittent and comes with load; a cap of 256 concurrent requests keeps
# a LoRA batch well below where it struck, at no measurable cost, so it is the adapter setting. ``P2A_LORA_ENGINE``
# names another for a run, and every prediction's pass record says which was used.
LORA_ENGINES = {
    "default": {},
    "eager": {"enforce_eager": True},
    "seqs256": {"max_num_seqs": 256},
    "seqs64": {"max_num_seqs": 64},
    "graphs128": {"compilation_config": {"max_cudagraph_capture_size": 128}},
}
ADAPTER_ENGINE = "seqs256"


class VllmBackend:
    def __init__(self, model, revision=None, adapter=None, max_model_len=16384, max_lora_rank=64, engine_kwargs=None):
        from vllm import LLM

        # Request stats on, which the offline LLM turns off by default: each output then carries its
        # scheduling and token timestamps, from which ``usage`` reads each request's inference time.
        kwargs = dict(model=model, revision=revision, max_model_len=max_model_len, gpu_memory_utilization=0.9,
                      enable_prefix_caching=True, disable_log_stats=False)
        # A multimodal checkpoint (Qwen3.8, Gemma 4) is served for text only: no memory kept for images
        # or audio. Harmless for a text model, which has no such inputs.
        if any(name in str(model).lower() for name in ("qwen3.8", "gemma-4")):
            kwargs["limit_mm_per_prompt"] = {"image": 0, "audio": 0, "video": 0}
        if adapter:
            kwargs.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=1)
            self.engine = os.environ.get("P2A_LORA_ENGINE", ADAPTER_ENGINE)
            kwargs.update(LORA_ENGINES[self.engine])
        else:
            self.engine = "default"
        kwargs.update(engine_kwargs or {})
        self.llm = LLM(**kwargs)
        # How many scoring requests one generate call carries; P2A_SCORE_CHUNK splits the pass.
        self.score_chunk = int(os.environ.get("P2A_SCORE_CHUNK", "0")) or None
        self.adapter = adapter
        # Per row prompt tokens, completion tokens and seconds of the last choose(), in prompt order.
        self.last_usage = []
        self.last_pass = {}
        self.max_num_seqs = self.llm.llm_engine.vllm_config.scheduler_config.max_num_seqs

    def _label_tokens(self, labels):
        """Room for the longest label: 8 tokens fit "unanswerable", but a long label name such as
        balance_not_updated_after_cheque_or_cash_deposit takes 16 on Granite, and a shorter limit
        would cut it off into a string that is no label."""
        tok = self.llm.get_tokenizer()
        return max(8, max(len(tok.encode(l, add_special_tokens=False)) for l in labels) + 2)

    def _chat(self, prompts, params, thinking, template_kwargs=None):
        import time

        lora = None
        if self.adapter:
            from vllm.lora.request import LoRARequest

            lora = LoRARequest("adapter", 1, self.adapter)
        kwargs = {**(template_kwargs or {}), "enable_thinking": thinking}
        started = time.monotonic()
        outs = self.llm.chat(prompts, params, lora_request=lora, chat_template_kwargs=kwargs)
        wall = time.monotonic() - started
        self.last_usage = usage(outs, wall)
        # The engine runs up to max_num_seqs requests at once; throughput is rows over this wall time.
        self.last_pass = {"wall_seconds": round(wall, 3), "concurrency": min(len(prompts), self.max_num_seqs),
                          "rows": len(prompts), "engine": "vllm", "engine_setting": self.engine}
        return outs

    def generate(self, prompts, temperature=None, top_p=None, max_tokens=2048, thinking=False, seed=0, n=1, template_kwargs=None):
        """Sampled replies. Temperature and top p left as None take the model's own (its generation_config,
        which the engine loads), with its top k and other settings."""
        params = self.llm.get_default_sampling_params()
        params.max_tokens, params.seed, params.n = max_tokens, seed, n
        if temperature is not None:
            params.temperature = temperature
        if top_p is not None:
            params.top_p = top_p
        return [[c.text for c in o.outputs] for o in self._chat(prompts, params, thinking, template_kwargs)]

    def choose(self, prompts, labels, thinking=False, think_tokens=4096, template_kwargs=None, label_probs=True):
        """The constrained label for each prompt. With ``label_probs``, a second pass scores every label
        after the same prompt (``label_distribution``), so each row also records a probability per
        label. With thinking, the label is parsed from the reply's end and no distribution is read:
        the reasoning is sampled text, and the label after it is not a constrained step."""
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        if thinking:
            from prompt2adapter.pipeline import render

            outs = self._chat(prompts, SamplingParams(temperature=0.0, max_tokens=think_tokens), True, template_kwargs)
            picked = [render.parse_label(o.outputs[0].text, labels) for o in outs]
            for u in self.last_usage:
                u.update(label_probs=None, probs_source="none: thinking")
            return picked
        params = SamplingParams(temperature=0.0, max_tokens=self._label_tokens(labels),
                                structured_outputs=StructuredOutputsParams(choice=labels))
        outs = self._chat(prompts, params, False, template_kwargs)
        picked = [o.outputs[0].text.strip() if o.outputs[0].text.strip() in labels else None for o in outs]
        if label_probs:
            # The scoring pass is not part of the decision: the choice pass's usage and timing stand.
            used, pass_ = self.last_usage, self.last_pass
            import time

            started = time.monotonic()
            dists = self.label_distribution(prompts, labels, template_kwargs)
            pass_ = {**pass_, "scoring_wall_seconds": round(time.monotonic() - started, 3),
                     "scoring_source": self.last_probs_source}
            self.last_usage, self.last_pass = used, pass_
            for u, d in zip(self.last_usage, dists):
                u.update(label_probs=d, probs_source=self.last_probs_source)
        return picked

    def label_distribution(self, prompts, labels, template_kwargs=None):
        """Each label's probability after each prompt, normalized over the label set, the same quantity
        the MLX and transformers backends compute, from prompt_logprobs over the label's tokens.

        Each label is scored whole, one request per prompt and label, the summed log probability of
        its tokens. vLLM turns the prefix cache off for any request with prompt log probabilities, so
        the pass recomputes each prompt once per label: cheap with two labels, slow with 77."""
        tok = self.llm.get_tokenizer()
        label_ids = {l: tok.encode(l, add_special_tokens=False) for l in labels}
        self.last_probs_source = "label_scores"
        return self._whole_label_distribution(prompts, labels, label_ids, template_kwargs)

    def _lora(self):
        if not self.adapter:
            return None
        from vllm.lora.request import LoRARequest

        return LoRARequest("adapter", 1, self.adapter)

    def _prompt_ids(self, prompts, template_kwargs):
        tok = self.llm.get_tokenizer()
        kwargs = {**(template_kwargs or {}), "enable_thinking": False}
        out = []
        for p in prompts:
            ids = tok.apply_chat_template(p, add_generation_prompt=True, tokenize=True, **kwargs)
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            out.append(list(ids))
        return out

    def _generate_chunks(self, requests, params):
        """``llm.generate`` over ``requests``, in chunks of ``score_chunk`` when set."""
        size = self.score_chunk or len(requests) or 1
        out = []
        for a in range(0, len(requests), size):
            part = requests[a:a + size]
            p = params[a:a + size] if isinstance(params, list) else params
            out.extend(self.llm.generate(part, p, lora_request=self._lora(), use_tqdm=False))
        return out

    def _whole_label_distribution(self, prompts, labels, label_ids, template_kwargs):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        requests, index = [], []
        for i, ids in enumerate(self._prompt_ids(prompts, template_kwargs)):
            for l in labels:
                requests.append(TokensPrompt(prompt_token_ids=ids + label_ids[l]))
                index.append((i, l, len(ids)))
        params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
        outs = self._generate_chunks(requests, params)
        scores = [dict() for _ in prompts]
        for (i, l, start), o in zip(index, outs):
            total = 0.0
            for pos, t in enumerate(label_ids[l]):
                entry = o.prompt_logprobs[start + pos]
                total += entry[t].logprob
            scores[i][l] = total
        return [normalized(s) for s in scores]

    def sample_labels(self, prompts, labels, n, seed=0, temperature=1.0, template_kwargs=None):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        params = SamplingParams(temperature=temperature, max_tokens=self._label_tokens(labels), n=n, seed=seed,
                                structured_outputs=StructuredOutputsParams(choice=labels))
        return [[c.text.strip() for c in o.outputs] for o in self._chat(prompts, params, False, template_kwargs)]


def usage(outs, batch_seconds):
    """Per request prompt tokens, completion tokens (thinking included) and seconds.

    Seconds are the request's own inference time, first scheduled to last token, from vLLM's request
    stats. Requests run batched, so these overlap: they measure the time one decision takes, not
    throughput. Where the stats are absent, each request gets the batch's wall time divided evenly,
    marked ``seconds_source: batch_share``."""
    rows = []
    for o in outs:
        m = getattr(o, "metrics", None)
        own = (m.last_token_ts - m.scheduled_ts) if m and m.last_token_ts and m.scheduled_ts else None
        rows.append({"prompt_tokens": len(o.prompt_token_ids or []),
                     "completion_tokens": sum(len(c.token_ids) for c in o.outputs),
                     "seconds": round(own, 4) if own is not None else None,
                     "seconds_source": "request" if own is not None else "batch_share",
                     "finish_reason": o.outputs[0].finish_reason if o.outputs else None,
                     "cached_tokens": getattr(o, "num_cached_tokens", None)})
    share = round(batch_seconds / len(rows), 4) if rows else None
    for r in rows:
        if r["seconds"] is None:
            r["seconds"] = share
    return rows


# ──────────────────────────────────────────────────────────────────────────
# MLX
# ──────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=2)
def _progress_line(done, total, elapsed):
    """``Processed prompts: 40%| | 40/100 [01:02<01:33]``, vLLM's progress line, which the demo's
    Evaluate step reads from a job's log (``serve/evaluate.progress``)."""
    def clock(x):
        return "?" if x is None else f"{int(x // 60):02d}:{int(x % 60):02d}"

    left = elapsed / done * (total - done) if done else None
    print(f"Processed prompts: {round(100 * done / total) if total else 100}%| | {done}/{total} "
          f"[{clock(elapsed)}<{clock(left)}]", flush=True)


def _mlx_load(path, adapter):
    from mlx_lm import load

    return load(path, adapter_path=adapter) if adapter else load(path)


class MlxBackend:
    """A model on MLX through mlx-lm; a laptop has one model resident. Labels are scored one prompt at
    a time; free text, and labels after thinking, are decoded in batches (``_batch``)."""

    # The most prompt and reply tokens decoded together in one batch: about 5 GB of KV cache on Granite
    # 4.2 8B (40 layers, 8 KV heads of 128, 16 bits), three thinking replies of 8,192 tokens.
    BATCH_TOKENS = 32768

    def __init__(self, model, adapter=None, model_is_path=False):
        self.path = model if model_is_path else mlx_path(model)
        self.model, self.tokenizer = _mlx_load(self.path, adapter)
        self.defaults = model_sampling(model if not model_is_path else None, self.path)
        # As VllmBackend.last_usage; prompts run one at a time here, so each row's seconds are its own.
        self.last_usage = []

    def prompt_ids(self, messages, thinking=False, template_kwargs=None):
        """The prompt's token ids through the model's chat template, ending in the assistant turn's
        opening; training (``mlx_train``) and prediction both use this, so they see one prompt."""
        kwargs = {**(template_kwargs or {}), "enable_thinking": thinking}
        try:
            enc = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **kwargs)
        except TypeError:
            enc = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        # Depending on the transformers version, the result is ids, a BatchEncoding or an Encoding.
        if hasattr(enc, "keys"):
            enc = enc["input_ids"]
        if hasattr(enc, "ids"):
            enc = enc.ids
        return [int(t) for t in enc]

    _ids = prompt_ids

    def _generate(self, ids, temperature, top_p, max_tokens, seed):
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        mx.random.seed(seed)
        sampler = make_sampler(**self._sampler_args(temperature, top_p))
        eos = set(getattr(self.tokenizer, "eos_token_ids", None) or [self.tokenizer.eos_token_id])
        out = []
        for (token, _), _ in zip(generate_step(mx.array(ids), self.model, max_tokens=max_tokens, sampler=sampler),
                                 range(max_tokens)):
            token = int(token)
            if token in eos:
                break
            out.append(token)
        return self.tokenizer.decode(out)

    def _batch(self, ids, temperature, top_p, max_tokens, seed, progress=False):
        """Replies to several prompts decoded together (mlx-lm's ``batch_generate``): on the 27B to 31B
        teachers, 8 prompts at once took about as long as one. One seed for the whole batch. With
        ``progress``, a line in vLLM's form after each chunk, which the demo's Evaluate step reads."""
        import mlx.core as mx
        from mlx_lm.generate import batch_generate
        from mlx_lm.sample_utils import make_sampler

        mx.random.seed(seed)
        sampler = make_sampler(**self._sampler_args(temperature, top_p))
        # In chunks whose prompts and replies together fit BATCH_TOKENS: every reply's KV cache is held
        # until the batch ends, and the thinking baseline over a test set (8,192 tokens each, every row
        # at once) would have asked for tens of GB on a laptop.
        import time

        started, total = time.monotonic(), len(ids)
        out, chunk, size = [], [], 0

        def run(chunk):
            out.extend(batch_generate(self.model, self.tokenizer, chunk, max_tokens=max_tokens, sampler=sampler).texts)
            mx.clear_cache()
            if progress:
                _progress_line(len(out), total, time.monotonic() - started)

        if progress:
            _progress_line(0, total, 0)
        for p in ids:
            if chunk and size + len(p) + max_tokens > self.BATCH_TOKENS:
                run(chunk)
                chunk, size = [], 0
            chunk.append(p)
            size += len(p) + max_tokens
        if chunk:
            run(chunk)
        return out

    def _sampler_args(self, temperature, top_p):
        """mlx-lm's sampler settings: those given, else the model's own (``model_sampling``), as vLLM
        applies a model's generation_config to what a request leaves out."""
        d = self.defaults
        temp = d.get("temperature", 1.0) if temperature is None else temperature
        top_p = d.get("top_p", 1.0) if top_p is None else top_p
        return {"temp": temp, "top_p": top_p if top_p and top_p < 1 else 0.0, "top_k": int(d.get("top_k") or 0),
                "min_p": float(d.get("min_p") or 0.0)}

    def generate(self, prompts, temperature=None, top_p=None, max_tokens=2048, thinking=False, seed=0, n=1, template_kwargs=None):
        if n == 1 and len(prompts) > 1:
            return [[t] for t in self._batch([self._ids(p, thinking, template_kwargs) for p in prompts],
                                             temperature, top_p, max_tokens, seed)]
        return [[self._generate(self._ids(p, thinking, template_kwargs), temperature, top_p, max_tokens, seed + j)
                 for j in range(n)] for p in prompts]

    def label_logprobs(self, ids, labels):
        """Total log probability of each label's tokens after the prompt ``ids``."""
        import mlx.core as mx

        out = {}
        for label in labels:
            tokens = self.tokenizer.encode(label, add_special_tokens=False)
            logits = self.model(mx.array(ids + tokens)[None])[0]
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            out[label] = sum(logp[len(ids) - 1 + i, t].item() for i, t in enumerate(tokens))
        return out

    def choose(self, prompts, labels, thinking=False, think_tokens=4096, template_kwargs=None):
        import time

        from prompt2adapter.pipeline import render

        result, self.last_usage = [], []
        pass_started = time.monotonic()
        if thinking and len(prompts) > 1:
            # Thinking replies are long, so they are decoded together; each row's seconds is then the
            # batch's wall time shared out, not its own.
            all_ids = [self._ids(p, True, template_kwargs) for p in prompts]
            texts = self._batch(all_ids, 0.0, 1.0, think_tokens, 0, progress=True)
            share = round((time.monotonic() - pass_started) / len(prompts), 4)
            for ids, text in zip(all_ids, texts):
                result.append(render.parse_label(text, labels))
                completion = len(self.tokenizer.encode(text, add_special_tokens=False))
                self.last_usage.append({"prompt_tokens": len(ids), "completion_tokens": completion, "seconds": share,
                                        "seconds_source": "batch_mean",
                                        "finish_reason": "length" if completion >= think_tokens else "stop",
                                        "label_probs": None, "probs_source": "none: thinking"})
            self.last_pass = {"wall_seconds": round(time.monotonic() - pass_started, 3), "concurrency": len(prompts),
                              "rows": len(prompts), "engine": "mlx"}
            return result
        total = len(prompts)
        for n, p in enumerate(prompts):
            # A progress line in vLLM's form every 25 rows, as the transformers backend prints, which the
            # demo's Evaluate step reads from the log (serve/evaluate.progress).
            if n % 25 == 0 and total > 25:
                _progress_line(n, total, time.monotonic() - pass_started)
            started = time.monotonic()
            ids = self._ids(p, thinking, template_kwargs)
            if thinking:
                text = self._generate(ids, 0.0, 1.0, think_tokens, 0)
                result.append(render.parse_label(text, labels))
                completion = len(self.tokenizer.encode(text, add_special_tokens=False))
                extra = {"finish_reason": "length" if completion >= think_tokens else "stop",
                         "label_probs": None, "probs_source": "none: thinking"}
            else:
                scores = self.label_logprobs(ids, labels)
                result.append(max(scores, key=scores.get))
                # Scored, not generated: the label's own tokens are what an answer would take.
                completion = len(self.tokenizer.encode(result[-1], add_special_tokens=False))
                extra = {"finish_reason": "stop", "label_probs": normalized(scores), "probs_source": "label_scores"}
            self.last_usage.append({"prompt_tokens": len(ids), "completion_tokens": completion,
                                    "seconds": round(time.monotonic() - started, 4), "seconds_source": "request",
                                    **extra})
        self.last_pass = {"wall_seconds": round(time.monotonic() - pass_started, 3), "concurrency": 1,
                          "rows": len(prompts), "engine": "mlx"}
        return result

    def sample_labels(self, prompts, labels, n, seed=0, temperature=1.0, template_kwargs=None):
        import math

        rng = _random.Random(seed)
        result = []
        for p in prompts:
            scores = self.label_logprobs(self._ids(p, False, template_kwargs), labels)
            top = max(scores.values())
            weights = [math.exp((scores[l] - top) / temperature) for l in labels]
            result.append(rng.choices(labels, weights=weights, k=n))
        return result
