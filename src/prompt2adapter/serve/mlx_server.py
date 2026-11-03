# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""A model on MLX behind the HTTP the demo server sends vLLM, for the demo's local mode.

One process serves one model on 127.0.0.1, as ``scripts/slurm/vllm_serve.sbatch`` serves one on a
compute node, and writes ``backend.json`` in its state directory the same way, so ``Backend`` finds
it and every caller's ``/v1/chat/completions`` request is unchanged
It answers what the demo asks of vLLM:

- ``chat_template_kwargs`` go to the chat template (``MlxBackend.prompt_ids``).
- ``structured_outputs: {"choice": [...]}``: each label is scored after the prompt and the most
  likely returned, as ``MlxBackend.choose`` labels.
- ``structured_outputs: {"json": ...}``: not enforced; the reply is written freely, and the caller
  parses it as the offline writer does (``writing.parse_input``).
- The reply's thinking is returned as ``reasoning``, apart from ``content``, split at the model's own
  thinking markers, as vLLM's reasoning parsers do.
- ``stream: true``: server sent events of ``reasoning`` and ``content`` deltas, then the usage.
- Requests that arrive together are decoded together (``MlxBackend._batch``), up to ``BATCH``.
- With ``--lora``, ``/v1/load_lora_adapter`` names an adapter, and a request whose ``model`` is
  that name is answered by the base with the adapter loaded; one adapter is resident at a time.

``thinking_token_budget`` is not enforced apart from ``max_tokens``, which the demo already sets to
the budget plus the answer's allowance.

    python -m prompt2adapter.serve.mlx_server --model ibm-granite/granite-4.2-8b --port 8301 --state DIR [--lora]
"""

import argparse
import asyncio
import json
import os
import queue
import secrets
import threading
import time
from pathlib import Path

BATCH = 8
# A batch's KV cache grows with every prompt's length plus its reply's allowance, so a batch is also
# capped in tokens: a thinking write (Granite 4.2 30B, 12,288 tokens allowed) goes two at a time, a
# write without thinking (2,048) eight at a time.
BATCH_TOKENS = 24576
# The model servers on one machine take turns on the GPU, one batch at a time: three teachers each
# decoding a full batch at once run Metal out of memory on a 64 GB Mac. The lock is a file every
# server on the machine opens (``--gpu-lock``, the local state directory's ``gpu.lock``).
GPU_LOCK = None
# How long the worker waits for more requests to join a batch, in seconds: the loop sends its writes
# within milliseconds of each other.
GATHER_SECONDS = 0.05


def split_thinking(tokenizer, text, prompt_opened):
    """``(reasoning, content)``: the reply's thinking apart from its answer, at the tokenizer's own
    markers (``<think>``/``</think>``, Gemma 4's ``<|channel>thought``/``<channel|>``). When the
    prompt itself opened the thinking (Qwen and Granite with thinking on), the reply starts inside it."""
    start, end = getattr(tokenizer, "think_start", None), getattr(tokenizer, "think_end", None)
    if not end or (end not in text and not prompt_opened):
        return "", text.strip()
    if end not in text:
        # Ran out of tokens while thinking: everything is thinking.
        return text.replace(start or "", "").strip(), ""
    before, after = text.split(end, 1)
    if start and start in before:
        before = before.split(start, 1)[1]
    return before.strip(), after.strip()


class _Turn:
    """This process's turn on the GPU, held while it runs one batch or one scoring."""

    def __enter__(self):
        if GPU_LOCK:
            import fcntl

            self.f = open(GPU_LOCK, "w")
            fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        # Give back what this turn cached, so the next server's turn has the memory.
        import mlx.core as mx

        mx.clear_cache()
        if GPU_LOCK:
            import fcntl

            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()


def _out_of_memory(e):
    return "Insufficient Memory" in str(e) or "OutOfMemory" in str(e)


class Worker:
    """The one thread that touches the model: MLX work stays on one thread, and requests queue here."""

    def __init__(self, model, lora):
        self.model_id, self.lora = model, lora
        self.adapters = {}
        self.inbox = queue.Queue()
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def llm(self, adapter=None):
        from prompt2adapter.pipeline import backends

        if adapter not in self._llms:
            # The base and one adapter at a time; mlx-lm applies a LoRA to a loaded model, so another
            # adapter is a fresh load of the base with it (the weights are mapped from disk, about 0.5 s).
            for key in [k for k in self._llms if k is not None]:
                del self._llms[key]
                backends._mlx_load.cache_clear()
            self._llms[adapter] = backends.MlxBackend(self.model_id, adapter=adapter)
        return self._llms[adapter]

    def _run(self):
        self._llms = {}
        try:
            self.llm(None)
            self.tokenizer = self._llms[None].tokenizer
            self.ready.set()
        except Exception as e:  # noqa: BLE001 - reported by /health and the log
            self.error = f"{type(e).__name__}: {e}"
            self.ready.set()
            return
        while True:
            first = self.inbox.get()
            batch = [first]
            if first["kind"] == "generate":
                deadline = time.monotonic() + GATHER_SECONDS
                tokens = first["max_tokens"] + 1024
                while len(batch) < BATCH and tokens + first["max_tokens"] + 1024 <= BATCH_TOKENS:
                    try:
                        nxt = self.inbox.get(timeout=max(0.0, deadline - time.monotonic()))
                    except queue.Empty:
                        break
                    if nxt["kind"] == "generate" and nxt["adapter"] == first["adapter"]:
                        batch.append(nxt)
                        tokens += nxt["max_tokens"] + 1024
                    else:
                        self._one(nxt)
                self._generate(batch)
            else:
                self._one(first)

    def _reply(self, item, value):
        item["loop"].call_soon_threadsafe(item["future"].set_result, value)

    def _fail(self, item, e):
        item["loop"].call_soon_threadsafe(item["future"].set_exception, e)

    def _one(self, item):
        with _Turn():
            self._one_now(item)

    def _one_now(self, item):
        try:
            if item["kind"] == "choose":
                llm = self.llm(item["adapter"])
                ids = llm.prompt_ids(item["messages"], False, item["template"])
                scores = llm.label_logprobs(ids, item["choices"])
                label = max(scores, key=scores.get)
                self._reply(item, {"text": label, "reasoning": "", "prompt_tokens": len(ids),
                                   "completion_tokens": len(llm.tokenizer.encode(label, add_special_tokens=False)),
                                   "finish_reason": "stop"})
            elif item["kind"] == "stream":
                self._stream(item)
            elif item["kind"] == "generate":
                self._generate([item])
        except Exception as e:  # noqa: BLE001 - returned to the caller as a 500
            self._fail(item, e)

    def _generate(self, batch):
        with _Turn():
            self._generate_now(batch)

    def _generate_now(self, batch):
        try:
            llm = self.llm(batch[0]["adapter"])
            ids = [llm.prompt_ids(b["messages"], b["thinking"], b["template"]) for b in batch]
            groups = {}
            for i, b in enumerate(batch):
                groups.setdefault((b["temperature"], b["top_p"]), []).append(i)
            texts = [None] * len(batch)
            for (temperature, top_p), idx in groups.items():
                try:
                    out = llm._batch([ids[i] for i in idx], temperature, top_p, max(batch[i]["max_tokens"] for i in idx),
                                     batch[idx[0]]["seed"])
                except RuntimeError as e:
                    if not _out_of_memory(e) or len(idx) == 1:
                        raise
                    # Too large together: each alone, so a full batch is not lost.
                    import mlx.core as mx

                    mx.clear_cache()
                    print(f"! batch of {len(idx)} ran out of memory; decoding them one at a time", flush=True)
                    out = [llm._batch([ids[i]], temperature, top_p, batch[i]["max_tokens"], batch[i]["seed"])[0] for i in idx]
                for i, t in zip(idx, out):
                    texts[i] = t
            for b, p, text in zip(batch, ids, texts):
                n = len(llm.tokenizer.encode(text, add_special_tokens=False))
                reasoning, content = split_thinking(llm.tokenizer, text, b["thinking"] and _opens_thinking(llm, p))
                self._reply(b, {"text": content, "reasoning": reasoning, "prompt_tokens": len(p), "completion_tokens": n,
                                "finish_reason": "length" if n >= b["max_tokens"] else "stop"})
        except Exception as e:  # noqa: BLE001
            for b in batch:
                self._fail(b, e)

    def _stream(self, item):
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        llm = self.llm(item["adapter"])
        ids = llm.prompt_ids(item["messages"], item["thinking"], item["template"])
        tok = llm.tokenizer
        mx.random.seed(item["seed"])
        sampler = make_sampler(**llm._sampler_args(item["temperature"], item["top_p"]))
        eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])
        in_thinking = item["thinking"] and _opens_thinking(llm, ids)
        start, end = getattr(tok, "think_start", None), getattr(tok, "think_end", None)
        out, sent, n, finish = [], "", 0, "length"
        put = item["events"]
        for (token, _), _ in zip(generate_step(mx.array(ids), llm.model, max_tokens=item["max_tokens"], sampler=sampler),
                                 range(item["max_tokens"])):
            token = int(token)
            if token in eos:
                finish = "stop"
                break
            out.append(token)
            n += 1
            text = tok.decode(out)
            new, sent = text[len(sent):], text
            if start and start in new and not in_thinking:
                in_thinking, new = True, new.split(start, 1)[1]
            if end and end in new:
                head, tail = new.split(end, 1)
                if head:
                    item["loop"].call_soon_threadsafe(put.put_nowait, {"reasoning": head})
                in_thinking, new = False, tail
            if new:
                item["loop"].call_soon_threadsafe(put.put_nowait, {"reasoning" if in_thinking else "content": new})
        item["loop"].call_soon_threadsafe(put.put_nowait, {"done": True, "finish_reason": finish,
                                                           "usage": {"prompt_tokens": len(ids), "completion_tokens": n}})


def _opens_thinking(llm, ids):
    """Whether the prompt ends inside an open thinking block (Qwen's and Granite's templates)."""
    start, end = getattr(llm.tokenizer, "think_start", None), getattr(llm.tokenizer, "think_end", None)
    if not start:
        return False
    tail = llm.tokenizer.decode(ids[-8:])
    return start in tail and (not end or tail.rfind(start) > tail.rfind(end))


def create_app(worker, key, served_name):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def check(request):
        given = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not secrets.compare_digest(given, key):
            raise HTTPException(401, "missing or wrong API key")

    @app.get("/health")
    def health():
        if worker.error:
            return JSONResponse({"error": worker.error}, status_code=500)
        return JSONResponse({"ok": worker.ready.is_set()}, status_code=200 if worker.ready.is_set() else 503)

    @app.get("/v1/models")
    def models(request: Request):
        check(request)
        return {"object": "list", "data": [{"id": m, "object": "model"} for m in [served_name, *worker.adapters]]}

    @app.post("/v1/load_lora_adapter")
    async def load_adapter(request: Request):
        check(request)
        if not worker.lora:
            raise HTTPException(400, "this server was started without --lora")
        body = await request.json()
        if not (Path(body["lora_path"]) / "adapters.safetensors").exists():
            raise HTTPException(400, f"no MLX adapter at {body['lora_path']} (adapters.safetensors)")
        worker.adapters[body["lora_name"]] = body["lora_path"]
        return {"loaded": body["lora_name"]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        check(request)
        if not worker.ready.is_set() or worker.error:
            raise HTTPException(503, worker.error or "the model is loading")
        body = await request.json()
        name = body.get("model") or served_name
        if name != served_name and name not in worker.adapters:
            raise HTTPException(404, f"no model {name}; served: {served_name}, adapters: {list(worker.adapters)}")
        template = dict(body.get("chat_template_kwargs") or {})
        thinking = bool(template.pop("enable_thinking", False))
        choices = (body.get("structured_outputs") or {}).get("choice")
        loop = asyncio.get_running_loop()
        item = {"loop": loop, "future": loop.create_future(), "messages": body["messages"], "template": template,
                "thinking": thinking, "adapter": worker.adapters.get(name), "seed": int(body.get("seed") or 0),
                # Left out, the model's own (MlxBackend._sampler_args), as vLLM does.
                "temperature": None if body.get("temperature") is None else float(body["temperature"]),
                "top_p": None if body.get("top_p") is None else float(body["top_p"]),
                "max_tokens": int(body.get("max_tokens") or 2048)}
        created = int(time.time())
        if body.get("stream"):
            item.update(kind="stream", events=asyncio.Queue())
            worker.inbox.put(item)

            async def events():
                while True:
                    e = await item["events"].get()
                    if e.get("done"):
                        yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": e["finish_reason"]}],
                                                     "usage": {**e["usage"], "total_tokens": sum(e["usage"].values())}}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    yield "data: " + json.dumps({"choices": [{"index": 0, "delta": e, "finish_reason": None}]}) + "\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")
        item.update(kind="choose" if choices and not thinking else "generate", choices=choices)
        worker.inbox.put(item)
        try:
            r = await item["future"]
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"! {item['kind']} failed: {type(e).__name__}: {e}\n{''.join(traceback.format_exception(e))[-1500:]}", flush=True)
            raise HTTPException(500, f"{type(e).__name__}: {e}")
        text = r["text"]
        if choices and thinking:
            # A choice after thinking: the label the reply ends on, as vLLM constrains the answer.
            from prompt2adapter.pipeline import render

            text = render.parse_label(text, choices) or text
        return {"id": f"chatcmpl-{secrets.token_hex(6)}", "object": "chat.completion", "created": created, "model": name,
                "choices": [{"index": 0, "finish_reason": r["finish_reason"],
                             "message": {"role": "assistant", "content": text, "reasoning": r["reasoning"] or None}}],
                "usage": {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                          "total_tokens": r["prompt_tokens"] + r["completion_tokens"]}}

    return app


def machine():
    """The Mac's chip and memory, as the header shows a GPU: "Apple M4 Max, 65536 MiB (MLX)"."""
    import subprocess

    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        mib = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) // 2 ** 20
        return f"{chip or 'Apple silicon'}, {mib} MiB (MLX)"
    except (OSError, ValueError):
        return "Apple silicon (MLX)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--lora", action="store_true", help="serve adapters by name, as vLLM's --enable-lora")
    ap.add_argument("--gpu-lock", help="a file the machine's model servers share, so they take turns on the GPU")
    a = ap.parse_args(argv)
    global GPU_LOCK
    GPU_LOCK = a.gpu_lock
    import uvicorn

    key = (a.state / "api_key").read_text().strip()
    worker = Worker(a.model, a.lora)
    print(f"+ mlx serve {a.model} on 127.0.0.1:{a.port}", flush=True)
    tmp = a.state / "backend.json.tmp"
    tmp.write_text(json.dumps({"job_id": f"local:{os.getpid()}", "node": "127.0.0.1", "port": a.port, "model": a.model,
                               "gpu": machine(), "local": True}))
    os.replace(tmp, a.state / "backend.json")
    # Stopping must free the memory at once: uvicorn would otherwise wait for the requests in flight,
    # and the worker thread would go on decoding its batch. A second's grace, then the process ends
    # without unwinding the model.
    uvicorn.run(create_app(worker, key, a.model), host="127.0.0.1", port=a.port, log_level="warning",
                timeout_graceful_shutdown=1)
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
