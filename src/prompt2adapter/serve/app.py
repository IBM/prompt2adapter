# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The prompt2adapter demo server: the UI, and the API it calls.

On a SLURM cluster it runs on the login node, which has no GPU, and each model runs in a vLLM job on
a GPU node (``backend.py``, ``cluster.py``), which this server starts, watches and proxies to. A
laptop reaches the server through an ssh tunnel (``scripts/connect.sh``). With ``--local`` every
model and job runs on this machine instead (``local.py``): on one NVIDIA GPU with vLLM, or on Apple
silicon with MLX. The server listens on 127.0.0.1 only, and every request needs the access token.

    scripts/demo.sh start              # on a cluster's login node: p2a-serve in tmux
    scripts/local.sh                   # on one machine
    p2a-serve --local --engine vllm

The token is in ``<state>/token``; the page keeps it in a cookie. ``STEPS`` lists the demo's steps;
docs/design.md describes each.
"""

import argparse
import asyncio
import json
import os
import secrets as secrets_mod
import socket
import time
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse

from prompt2adapter.serve import backend as backend_mod
from prompt2adapter.serve import mode as mode_mod
from prompt2adapter.serve import flows as flows_mod
from prompt2adapter.serve import loop as loop_mod
from prompt2adapter.serve import samples as samples_mod

STATIC = Path(__file__).parent / "static"
# The fields of a row in a recorded split under data/, which holds ids, labels and provenance but no
# inputs; an upload of such rows is told what to upload instead.
ID_ONLY_FIELDS = {"id", "label", "source", "source_file", "source_line", "task_id", "conversation_id", "group_id",
                  "turn", "domain", "source_label", "question_type", "multi_turn", "last_turn_author",
                  "n_reference_contexts", "documents", "rag_top5_has_reference", "test_ineligible",
                  "last_user_sha1", "excluded_train_overlap", "source_split", "source_row", "toxicity"}
from prompt2adapter.stages.paths import ROOT as REPO_ROOT_PATH  # noqa: E402
COOKIE = "p2a_token"

# The demo's steps, in order, as the UI lays them out.
STEPS = [
    {"id": "task", "title": "Describe the task", "summary": "A task description and a few labeled examples."},
    {"id": "generate", "title": "Generate and annotate",
     "summary": "Your seeds; three teachers write and label rows from them; you review each row, and may certify the labels."},
    {"id": "train", "title": "Train", "summary": "LoRA and aLoRA adapters on the student."},
    {"id": "evaluate", "title": "Evaluate",
     "summary": "A test set you provide or create; every system scored on it, with tokens and time per decision."},
    {"id": "compare", "title": "Compare", "summary": "One instance, answered by the teachers, the prompted student and each adapter, side by side."},
]


def create_app(backend, token, on_listening=None):
    """The server. ``on_listening`` runs once uvicorn accepts connections (its lifespan start)."""
    import contextlib

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        if on_listening:
            on_listening()
        yield

    app = FastAPI(title="prompt2adapter", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    def authorized(request: Request):
        given = request.cookies.get(COOKIE) or request.headers.get("authorization", "").removeprefix("Bearer ")
        if not (given and secrets_mod.compare_digest(given, token)):
            raise HTTPException(401, "missing or wrong token")

    @app.get("/")
    def index(request: Request):
        given = request.query_params.get("token")
        if given:
            if not secrets_mod.compare_digest(given, token):
                raise HTTPException(401, "wrong token")
            response = RedirectResponse("/")
            response.set_cookie(COOKIE, token, httponly=True, samesite="strict")
            return response
        authorized(request)
        return FileResponse(STATIC / "index.html")

    @app.get("/api/steps", dependencies=[Depends(authorized)])
    def steps():
        return STEPS

    @app.get("/api/backend", dependencies=[Depends(authorized)])
    def backend_status():
        return backend.status()

    @app.get("/api/models", dependencies=[Depends(authorized)])
    def models_list():
        """The teachers the header offers; the GPU job serves one of them."""
        return backend_mod.models()

    @app.get("/api/mode", dependencies=[Depends(authorized)])
    def mode():
        """Where models run: on the cluster as SLURM jobs, or on this machine (``--local``), with MLX or vLLM."""
        from prompt2adapter.serve import local, mode as mode_mod

        return {"local": local.ENABLED, "engine": mode_mod.ENGINE if local.ENABLED else "slurm",
                "where": local.where() if local.ENABLED else None,
                "memory_gb": round(local.memory_gb(), 1) if local.ENABLED else None,
                "running": [m for m in local.running_models().values()] if local.ENABLED else []}

    @app.get("/api/students", dependencies=[Depends(authorized)])
    def students_list():
        """The models adapters can be trained on, for the Generate step."""
        return backend_mod.students()

    @app.post("/api/backend/start", dependencies=[Depends(authorized)])
    async def backend_start(request: Request):
        """Start the GPU job; with a model other than the one running, switch to it."""
        body = await request.json() if await request.body() else {}
        try:
            return backend.start(body.get("model"))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/backend/stop", dependencies=[Depends(authorized)])
    async def backend_stop(request: Request):
        """Stop the header's teacher. Its job may also be one of the loop's three; then this refuses
        unless ``force`` is set, so a page can ask first."""
        body = await request.json() if await request.body() else {}
        if getattr(backend, "loop_models", None) and backend.model in backend.loop_models and not body.get("force"):
            raise HTTPException(409, f"{backend.model} is also one of the Generate and annotate loop's teachers; "
                                     "stopping it stops the loop's generation too")
        return backend.stop()

    def completion_request(body):
        """The vLLM request for a chat turn from the page: base model or an adapter, thinking on or off."""
        payload = {"model": body.get("adapter") or backend.location()["model"], "messages": body["messages"],
                   "max_tokens": int(body.get("max_tokens", 2048))}
        # Try the model: the model's own sampling settings, unless the page sends a temperature.
        if body.get("temperature") is not None:
            payload["temperature"] = float(body["temperature"])
        if "thinking" in body:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(body["thinking"])}
        return payload

    @app.post("/api/chat", dependencies=[Depends(authorized)])
    async def chat(request: Request):
        """One chat completion, whole. The reply's ``reasoning`` is the thinking, ``content`` the answer."""
        if not backend.healthy():
            raise HTTPException(503, "the model backend is not ready")
        payload = completion_request(await request.json())
        async with httpx.AsyncClient(timeout=300) as client:
            r = await client.post(f"{backend.url}/v1/chat/completions", json=payload,
                                  headers={"Authorization": f"Bearer {backend.api_key}"})
        return JSONResponse(r.json(), status_code=r.status_code)

    @app.post("/api/chat/stream", dependencies=[Depends(authorized)])
    async def chat_stream(request: Request):
        """One chat completion as server sent events, each ``{"reasoning": ..., "content": ...}`` holding the
        text added since the last, then ``{"done": true, "finish_reason": ..., "usage": ...}``."""
        if not backend.healthy():
            raise HTTPException(503, "the model backend is not ready")
        payload = {**completion_request(await request.json()), "stream": True,
                   "stream_options": {"include_usage": True}}
        url, headers = f"{backend.url}/v1/chat/completions", {"Authorization": f"Bearer {backend.api_key}"}

        async def events():
            finish = usage = None
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", url, json=payload, headers=headers) as r:
                    if r.status_code != 200:
                        yield f"data: {json.dumps({'error': (await r.aread()).decode(errors='replace')})}\n\n"
                        return
                    async for line in r.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        chunk = json.loads(line[6:])
                        usage = chunk.get("usage") or usage
                        for choice in chunk.get("choices", []):
                            delta = choice.get("delta", {})
                            part = {k: delta[k] for k in ("reasoning", "content") if delta.get(k)}
                            if part:
                                yield f"data: {json.dumps(part)}\n\n"
                            finish = choice.get("finish_reason") or finish
            yield f"data: {json.dumps({'done': True, 'finish_reason': finish, 'usage': usage})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/flows", dependencies=[Depends(authorized)])
    def flows_list():
        """The example flows for "Describe the task": shipped ones, then the person's saved ones."""
        return flows_mod.list_flows(backend.state)

    @app.get("/api/flows/{name}", dependencies=[Depends(authorized)])
    def flow_get(name: str):
        try:
            return flows_mod.load(backend.state, name)
        except flows_mod.FlowError as e:
            raise HTTPException(404, str(e))

    @app.post("/api/flows/samples/prompts", dependencies=[Depends(authorized)])
    async def flow_sample_prompts(request: Request):
        """The two prompts a sample sends for the flow as described now, without asking any model: the
        writing prompt (for the first label, with the flow's examples and the note) and the labeling
        prompt, around a placeholder input. Body: the flow, and ``note``."""
        from prompt2adapter.pipeline import contract as contract_mod

        body = await request.json()
        try:
            c, reqs = samples_mod.requests(body["flow"], 1, body.get("note", ""), 0)
        except (KeyError, contract_mod.ContractError) as e:
            raise HTTPException(400, str(e))
        return {"write": reqs[0]["prompt"], "target": reqs[0]["target"],
                "label": c.prompt_text("[the input the teacher wrote, rendered as the teachers see it]")}

    # Wording suggestions (serve/wording.py): the header's teacher proposes clearer text for a field, or a
    # rule for a sample it labeled differently from the label asked for; the page shows each to accept,
    # edit or dismiss, and saves nothing itself.
    from prompt2adapter.serve import wording as wording_mod

    async def ask_teacher(prompt, max_tokens):
        if not backend.healthy():
            raise HTTPException(503, "the header's teacher is not ready; start it at the top right")
        body = {"model": backend.location()["model"], "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": {"enable_thinking": False}}
        async with httpx.AsyncClient(timeout=600) as client:
            r = await client.post(f"{backend.url}/v1/chat/completions", json=body,
                                  headers={"Authorization": f"Bearer {backend.api_key}"})
        if r.status_code != 200:
            raise HTTPException(502, f"the teacher did not answer: {r.text[:300]}")
        return (r.json()["choices"][0]["message"].get("content") or "").strip(), backend.location()["model"]

    @app.post("/api/flows/wording", dependencies=[Depends(authorized)])
    async def flow_wording(request: Request):
        """Clearer wording for one field, keeping its meaning. Body: the flow and ``field`` (description,
        instruction, or definition:<label>)."""
        from prompt2adapter.pipeline import contract as contract_mod

        body = await request.json()
        try:
            c = samples_mod.contract_of(body["flow"])
            prompt = wording_mod.rephrase_request(c, str(body.get("field", "")))
        except (KeyError, ValueError, contract_mod.ContractError) as e:
            raise HTTPException(400, str(e))
        text, model = await ask_teacher(prompt, 600)
        return {"field": body["field"], "current": wording_mod.field_text(c, body["field"]),
                "suggested": wording_mod.clean(text), "model": model}

    @app.post("/api/flows/wording/rule", dependencies=[Depends(authorized)])
    async def flow_wording_rule(request: Request):
        """One rule that settles a sample the teacher labeled differently from the label asked for.
        Body: the flow and ``sample``: the sample's input row, ``target`` and ``label``."""
        from prompt2adapter.pipeline import contract as contract_mod

        body = await request.json()
        try:
            c = samples_mod.contract_of(body["flow"])
            s = body["sample"]
            prompt = wording_mod.rule_request(c, {"input": samples_mod.render.render(c, s["row"]),
                                                  "target": s["target"], "label": s["label"]})
        except (KeyError, ValueError, contract_mod.ContractError) as e:
            raise HTTPException(400, str(e))
        text, model = await ask_teacher(prompt, 300)
        rule = wording_mod.parse_rule(c, text)
        if rule is None:
            raise HTTPException(502, f"the teacher's answer did not name a label and a rule: {text[:200]}")
        return {**rule, "model": model}

    @app.post("/api/flows/samples", dependencies=[Depends(authorized)])
    async def flow_samples(request: Request):
        """Sample inputs for the flow being described, written by the served model, each with the
        label it was asked for and the label the model then gives it blind. Body: the flow, plus
        ``n`` (at most 6), ``note`` (extra guidance for the writer) and ``seed``."""
        import asyncio

        from prompt2adapter.pipeline import contract as contract_mod

        if not backend.healthy():
            raise HTTPException(503, "the model backend is not ready")
        body = await request.json()
        try:
            c, reqs = samples_mod.requests(body["flow"], body.get("n", 3), body.get("note", ""), int(body.get("seed", 0)))
        except (KeyError, contract_mod.ContractError) as e:
            raise HTTPException(400, str(e))
        url, headers = f"{backend.url}/v1/chat/completions", {"Authorization": f"Bearer {backend.api_key}"}
        model, sampling = backend.location()["model"], samples_mod.prompts.load()["sampling"]
        thinking = bool(body.get("thinking", False))

        async def one(client, i, req):
            gen = sampling["generate"]
            r = await client.post(url, headers=headers, json={
                "model": model, "messages": [{"role": "user", "content": req["prompt"]}],
                "seed": int(body.get("seed", 0)) + i,
                "max_tokens": gen["max_tokens"] + (gen["extra_tokens_when_thinking"] if thinking else 0),
                "chat_template_kwargs": {"enable_thinking": thinking}})
            reply = r.json()["choices"][0]["message"] if r.status_code == 200 else {}
            row = samples_mod.parse(c, reply.get("content") or "")
            out = {"target": req["target"], "style": req["style"], "difficulty": req["difficulty"],
                   "documents": req["documents"].strip(), "row": row}
            if row is None:
                return {**out, "error": "the reply was not an input in the expected shape",
                        "raw": (reply.get("content") or r.text)[:2000]}
            r = await client.post(url, headers=headers, json={
                "model": model, "messages": samples_mod.label_messages(c, row), "temperature": 0.0, "max_tokens": 16,
                "chat_template_kwargs": {"enable_thinking": False},
                "structured_outputs": {"choice": c.label_names}})
            out["label"] = (r.json()["choices"][0]["message"].get("content") or "").strip() if r.status_code == 200 else None
            return out

        async with httpx.AsyncClient(timeout=600) as client:
            results = await asyncio.gather(*(one(client, i, q) for i, q in enumerate(reqs)))
        return {"model": model, "samples": results}

    @app.post("/api/flows/{name}", dependencies=[Depends(authorized)])
    async def flow_save(name: str, request: Request):
        try:
            return flows_mod.save(backend.state, name, await request.json())
        except flows_mod.FlowError as e:
            raise HTTPException(400, str(e))

    # ---- Generate and annotate ------------------------------------------------------------------
    from prompt2adapter.serve import seeds as seeds_mod

    teachers_ = loop_mod.Teachers(backend.state, pool=getattr(backend, "pool", None))
    job = loop_mod.Job()

    def run_of(task, name):
        try:
            run = loop_mod.run_path(task, name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not (run / "demo.json").exists():
            raise HTTPException(404, f"no demo run {task}/{name}")
        return run

    def seed_box(task, name):
        run = run_of(task, name)
        return run, loop_mod.contract_mod.load(run / "contract.yaml")

    def header_model():
        """The model the header's teacher serves, which the loop's Stop leaves running."""
        return getattr(backend, "model", None)

    async def body_of(request):
        return await request.json() if await request.body() else {}

    @app.get("/api/teachers", dependencies=[Depends(authorized)])
    def teachers_status():
        # Locally the loop loads each teacher in turn, so it is always ready to start.
        return {"teachers": teachers_.status(), "ready": mode_mod.LOCAL or teachers_.ready(), "header_model": header_model(),
                "one_at_a_time": mode_mod.LOCAL}

    @app.post("/api/teachers/start", dependencies=[Depends(authorized)])
    def teachers_start():
        return teachers_.start()

    @app.post("/api/teachers/stop", dependencies=[Depends(authorized)])
    def teachers_stop():
        """Stop the loop's teachers but the header's, which the header's own Stop ends."""
        return teachers_.stop(keep=[header_model()])

    @app.get("/api/runs", dependencies=[Depends(authorized)])
    def runs_list():
        return loop_mod.list_runs()

    @app.post("/api/runs/{task}/{name}/remove", dependencies=[Depends(authorized)])
    async def runs_remove(task: str, name: str):
        """Take a demo run off the page; it moves to runs/archive/<task>/. Refused while a teacher job,
        a training job or an evaluation job runs on it."""
        from prompt2adapter.serve import evaluate as evaluate_mod

        run = run_of(task, name)
        if job.busy() and job.state.get("run") == f"{task}/{name}":
            raise HTTPException(409, f"{job.state.get('kind', 'a job')} is running on this run; wait for it or let it finish")
        student = loop_mod.meta(run).get("student") or backend_mod.DEFAULT_MODEL
        try:
            busy = [k["kind"] for k in train_mod.status(run, student)["kinds"] if k["state"] in ("pending", "running")]
            busy += [x["name"] for x in evaluate_mod.status(run, student)["systems"] if x["state"] in ("pending", "running")]
        except (ValueError, KeyError):
            busy = []
        if busy:
            raise HTTPException(409, f"jobs are running on this run ({', '.join(busy)}); cancel them first")
        dest = loop_mod.remove_run(run)
        return {"moved_to": str(dest.relative_to(REPO_ROOT_PATH))}

    @app.post("/api/runs", dependencies=[Depends(authorized)])
    async def runs_create(request: Request):
        """A new demo run from the flow on the task page. Body: the flow, ``student``, optional ``name``."""
        body = await request.json()
        try:
            return loop_mod.create_run(body["flow"], body.get("name"), body.get("student"))
        except (KeyError, ValueError, SystemExit) as e:
            raise HTTPException(400, str(e))

    @app.get("/api/runs/{task}/{name}", dependencies=[Depends(authorized)])
    def run_summary(task: str, name: str):
        here = job.state.get("run") == f"{task}/{name}"
        out = {**loop_mod.summary(run_of(task, name)), "job": {**job.state, "now": time.time()} if here else None}
        # A round is interrupted only when no job is running on it now.
        if here and job.busy():
            out["interrupted"] = []
        return out

    @app.get("/api/runs/{task}/{name}/job", dependencies=[Depends(authorized)])
    def run_job(task: str, name: str):
        return {**job.state, "now": time.time()} if job.state.get("run") == f"{task}/{name}" else {"running": False}

    @app.post("/api/runs/{task}/{name}/job/stop", dependencies=[Depends(authorized)])
    def run_job_stop(task: str, name: str):
        """Stop the run's running job (generation, measuring, relabeling, writing the test set): no new
        request is sent, those already sent finish, and what was done is kept."""
        if job.state.get("run") != f"{task}/{name}" or not job.stop():
            raise HTTPException(409, "no job is running on this run")
        return {**job.state, "now": time.time()}

    def work(name):
        """The loop's function for a job: ``loop``'s, or in local mode ``local_loop``'s, which loads one
        teacher at a time, since three do not fit in a laptop's memory together."""
        if mode_mod.LOCAL:
            from prompt2adapter.serve import local_loop

            return getattr(local_loop, name)
        return getattr(loop_mod, name)

    def start_job(task, name, kind, fn, **info):
        # Locally the job starts each teacher itself, one at a time.
        if not mode_mod.LOCAL and not teachers_.ready():
            raise HTTPException(409, "start all three teachers and wait until they are ready")
        try:
            return job.start(fn, run=f"{task}/{name}", kind=kind, **info)
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    # The seed box. Every change is refused once certification has started (loop.check_open).
    @app.get("/api/runs/{task}/{name}/seeds", dependencies=[Depends(authorized)])
    def seeds_list(task: str, name: str):
        run, _ = seed_box(task, name)
        votes = loop_mod.seed_votes(run)
        return {"seeds": [{**r, "votes": (votes.get(r["id"]) or {}).get("votes")} for r in seeds_mod.load(run)]}

    @app.post("/api/runs/{task}/{name}/seeds", dependencies=[Depends(authorized)])
    async def seeds_add(task: str, name: str, request: Request):
        """Add seeds. Body: ``text`` (an upload's or a paste's contents, JSONL or CSV) with ``filename``
        and ``source`` ("uploaded" or "pasted"), or ``row`` (one row written by hand). Returns the rows
        added and the rows refused, each with where it was and why."""
        run, c = seed_box(task, name)
        body = await request.json()
        try:
            loop_mod.check_open(run)
        except ValueError as e:
            raise HTTPException(409, str(e))
        if "row" in body:
            return seeds_mod.add(run, c, [("your example", body["row"], None)], "written by you")
        source = body.get("source") if body.get("source") in ("uploaded", "pasted") else "pasted"
        items = seeds_mod.parse_text(c, body.get("text", ""), body.get("filename", ""))
        if not items:
            raise HTTPException(400, "no rows in the text")
        return seeds_mod.add(run, c, items, source)

    @app.get("/api/runs/{task}/{name}/seeds/generate/progress", dependencies=[Depends(authorized)])
    def seeds_generate_progress(task: str, name: str):
        """How far the request for seeds from the header's teacher is: written, labeled, unusable."""
        run, _ = seed_box(task, name)
        return {**loop_mod.HEADER_SEED_PROGRESS.get(str(run), {}), "now": time.time()}

    @app.post("/api/runs/{task}/{name}/seeds/generate", dependencies=[Depends(authorized)])
    async def seeds_generate(task: str, name: str, request: Request):
        """Start seeds written by the header's teacher. Body: ``n`` (default 4), ``note``, ``thinking``, ``seed``,
        and ``temperature`` (the writer's; the generation prompt's when absent)."""
        run, _ = seed_box(task, name)
        if not backend.healthy():
            raise HTTPException(503, "the header's teacher is not ready; start it at the top right")
        body = await body_of(request)
        # Started as the server's own task, so leaving the page does not stop it; the page follows it
        # through /seeds/generate/progress, which carries the result once it is done.
        try:
            temperature = body.get("temperature")
            temperature = None if temperature in (None, "") else float(temperature)
            lo, hi = loop_mod.SEED_TEMPERATURE_RANGE
            if temperature is not None and not lo <= temperature <= hi:
                raise ValueError(f"temperature is {lo} to {hi}")
            return loop_mod.start_header_seeds(backend, run, int(body.get("n", 4)), str(body.get("note", "")),
                                               bool(body.get("thinking", False)), int(body.get("seed", 0)), temperature)
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/runs/{task}/{name}/seeds/{rid:path}/remove", dependencies=[Depends(authorized)])
    def seeds_remove(task: str, name: str, rid: str):
        run, _ = seed_box(task, name)
        try:
            loop_mod.check_open(run)
            return seeds_mod.remove(run, rid)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/runs/{task}/{name}/seeds/{rid:path}", dependencies=[Depends(authorized)])
    async def seeds_update(task: str, name: str, rid: str, request: Request):
        """Change one seed. Body: any of ``label``, ``input`` (the row's new content), ``kept``."""
        run, c = seed_box(task, name)
        body = await request.json()
        try:
            loop_mod.check_open(run)
            return seeds_mod.update(run, c, rid, body.get("label"), body.get("input"), body.get("kept"))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))

    # The test set (serve/testset.py): the task's recorded split, an upload or paste, or rows a
    # model writes and the person labels. Frozen once the run has predictions on it.
    from prompt2adapter.serve import testset as testset_mod

    def test_open(run):
        try:
            testset_mod.check_open(run)
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/test_writers", dependencies=[Depends(authorized)])
    def test_writers():
        """The models that may write a test set, each with its GPU job's state."""
        import concurrent.futures

        writers = backend_mod.test_writers()
        # Asked side by side: each status may call squeue, 3 seconds or more here.
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(writers)) as pool:
            states = list(pool.map(lambda m: teachers_.pool.get(m["model"]).status(), writers))
        return [{**m, "teacher": m["model"] in teachers_.backends, "status": st} for m, st in zip(writers, states)]

    @app.post("/api/test_writers/start", dependencies=[Depends(authorized)])
    async def test_writer_start(request: Request):
        model = (await body_of(request)).get("model")
        if model not in {m["model"] for m in backend_mod.test_writers()}:
            raise HTTPException(400, f"{model} is not a test writer")
        try:
            return teachers_.pool.get(model).start(model)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))

    @app.post("/api/test_writers/stop", dependencies=[Depends(authorized)])
    async def test_writer_stop(request: Request):
        """Stop a test writer that is not one of the teachers (they are stopped from their own panel)."""
        model = (await body_of(request)).get("model")
        if model not in {m["model"] for m in backend_mod.test_writers()}:
            raise HTTPException(400, f"{model} is not a test writer")
        if model in teachers_.backends or model == header_model():
            raise HTTPException(400, "a teacher is stopped from the teachers' panel or the header")
        return teachers_.pool.get(model).stop()

    @app.post("/api/runs/{task}/{name}/test/recorded", dependencies=[Depends(authorized)])
    def test_recorded(task: str, name: str):
        """Add the task's recorded test split."""
        run, c = seed_box(task, name)
        test_open(run)
        dirs = loop_mod.split_dirs(c.name)
        if dirs is None:
            raise HTTPException(404, f"task {c.name} has no recorded test split")
        return testset_mod.use_recorded(run, *dirs)

    @app.post("/api/runs/{task}/{name}/test", dependencies=[Depends(authorized)])
    async def test_add(task: str, name: str, request: Request):
        """Add labeled test rows. Body: ``text`` (JSONL or CSV, as the seed box reads), ``filename``, ``source``."""
        run, c = seed_box(task, name)
        test_open(run)
        body = await request.json()
        items = seeds_mod.parse_text(c, body.get("text", ""), body.get("filename", ""))
        if not items:
            raise HTTPException(400, "no rows in the text")
        source = body.get("source") if body.get("source") in ("uploaded", "pasted") else "pasted"
        out = testset_mod.add_rows(run, items, source)
        if not out["added"] and items and all(row is not None and set(row) <= ID_ONLY_FIELDS for _, row, _ in items):
            # A recorded split under data/ holds ids and labels, not the inputs.
            out["hint"] = ("These rows have ids and labels but no inputs, as the data/<task>/*.ids.jsonl files do. "
                           "Use the task's recorded test split below, or upload the file "
                           "scripts/prepare_data.py writes under demo/test_sets/.")
        return out

    @app.post("/api/runs/{task}/{name}/test/clear", dependencies=[Depends(authorized)])
    async def test_clear(task: str, name: str, request: Request):
        """Take out one source's rows. Body: ``which``: recorded, uploaded or written."""
        run, _ = seed_box(task, name)
        test_open(run)
        which = (await body_of(request)).get("which")
        if which not in ("recorded", "uploaded", "written"):
            raise HTTPException(400, "which is recorded, uploaded or written")
        testset_mod.clear(run, which)
        await asyncio.to_thread(loop_mod.refresh_flags, run, loop_mod.contract_mod.load(run / "contract.yaml"))
        return testset_mod.summary(run)

    @app.post("/api/runs/{task}/{name}/test/remove_all", dependencies=[Depends(authorized)])
    async def test_remove_all(task: str, name: str):
        """Take out the whole test set; scores made on it are set aside. Refused while an
        evaluation job runs on it."""
        from prompt2adapter.serve import evaluate as evaluate_mod

        run, c = seed_box(task, name)
        for base in {a.get("base") for a in compare_mod.adapters(run)} | {"granite-4.2-8b"}:
            try:
                st = evaluate_mod.status(run, base)
            except ValueError:
                continue
            if any(x["state"] in ("pending", "running") for x in st["systems"]):
                raise HTTPException(409, "an evaluation job is running on this test set; cancel it first")
        moved = testset_mod.remove_all(run)
        return {"set_aside": str(moved.relative_to(run)) if moved else None, "test": testset_mod.summary(run)}

    @app.post("/api/runs/{task}/{name}/test/write", dependencies=[Depends(authorized)])
    async def test_write(task: str, name: str, request: Request):
        """Have a model write test inputs for the person to label. Body: ``model``, ``n``, ``seed``."""
        run, _ = seed_box(task, name)
        test_open(run)
        body = await body_of(request)
        model, n = body.get("model"), int(body.get("n", 20))
        if model not in {m["model"] for m in backend_mod.test_writers()}:
            raise HTTPException(400, f"{model} is not a test writer")
        if not 1 <= n <= loop_mod.MAX_GENERATE:
            raise HTTPException(400, f"write 1 to {loop_mod.MAX_GENERATE} rows at a time")
        b = teachers_.pool.get(model)
        if not b.healthy():
            raise HTTPException(409, f"start {model.split('/')[-1]} first and wait until it is ready")
        try:
            return job.start(lambda j: loop_mod.write_test(j, run, b, model, n, int(body.get("seed", 0))),
                             run=f"{task}/{name}", kind="write the test set", writer=model)
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/runs/{task}/{name}/test/rows/{rid:path}", dependencies=[Depends(authorized)])
    async def test_label(task: str, name: str, rid: str, request: Request):
        """The person's label for a written test row, or its removal. Body: ``label`` or ``remove``."""
        run, c = seed_box(task, name)
        body = await request.json()
        try:
            row = testset_mod.label_written(run, rid, body.get("label"), bool(body.get("remove")))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"row": row, "test": testset_mod.summary(run)}

    @app.post("/api/runs/{task}/{name}/test/refresh", dependencies=[Depends(authorized)])
    async def test_refresh(task: str, name: str):
        """After the test changes: the filters again, so a generated row close to a test row stops training."""
        run, c = seed_box(task, name)
        return await asyncio.to_thread(loop_mod.refresh_flags, run, c)

    # Generation and the person's review of each row.
    # The job endpoints are async: a background task needs the server's event loop, which a plain
    # function, run in a worker thread, does not have.
    @app.post("/api/runs/{task}/{name}/generate", dependencies=[Depends(authorized)])
    async def run_generate(task: str, name: str, request: Request):
        """Generate rows in the background. Body: ``n`` (default 20, across the three teachers),
        ``mode`` (review_all, problematic or trust), ``seed``."""
        run, _ = seed_box(task, name)
        body = await body_of(request)
        n, mode = int(body.get("n", 20)), body.get("mode", "review_all")
        if not 1 <= n <= loop_mod.MAX_GENERATE:
            raise HTTPException(400, f"generate 1 to {loop_mod.MAX_GENERATE} rows at a time")
        if mode not in loop_mod.review_mod.MODES:
            raise HTTPException(400, f"mode is one of {', '.join(loop_mod.review_mod.MODES)}")
        try:
            loop_mod.check_open(run)
        except ValueError as e:
            raise HTTPException(409, str(e))
        seed = int(body.get("seed", loop_mod.meta(run).get("next_round", 1) * 1000))
        return start_job(task, name, f"generate {n}", lambda j: work("generate")(j, run, teachers_, n, mode, seed),
                         mode=mode, n=n)

    @app.post("/api/runs/{task}/{name}/resume", dependencies=[Depends(authorized)])
    async def run_resume(task: str, name: str, request: Request):
        """Finish an interrupted generation round. Body: ``round``, ``mode``."""
        run, _ = seed_box(task, name)
        body = await body_of(request)
        k, mode = int(body.get("round", 0)), body.get("mode", "review_all")
        if k not in {r["round"] for r in loop_mod.interrupted_rounds(run)}:
            raise HTTPException(409, f"round {k} is not an interrupted round of this run")
        return start_job(task, name, "generate", lambda j: loop_mod.resume_round(j, run, teachers_, k, mode), mode=mode)

    @app.post("/api/runs/{task}/{name}/measure", dependencies=[Depends(authorized)])
    async def run_measure(task: str, name: str):
        """Have the teachers label the seeds not yet measured."""
        run, _ = seed_box(task, name)
        return start_job(task, name, "measure the teachers", lambda j: work("measure_seeds")(j, run, teachers_))

    @app.post("/api/runs/{task}/{name}/relabel", dependencies=[Depends(authorized)])
    async def run_relabel(task: str, name: str):
        """After the definition changes: every generated row and seed labeled again."""
        run, _ = seed_box(task, name)
        return start_job(task, name, "relabel", lambda j: work("relabel")(j, run, teachers_))

    @app.get("/api/runs/{task}/{name}/rows", dependencies=[Depends(authorized)])
    def run_rows(task: str, name: str, since: int = 0):
        """The generated rows from position ``since`` on, with the counts, for the page to add as they arrive."""
        run, c = seed_box(task, name)
        return {"rows": loop_mod.review_mod.page_rows(run, c, since), "counts": loop_mod.review_mod.counts(run)}

    @app.post("/api/runs/{task}/{name}/rows/{rid:path}", dependencies=[Depends(authorized)])
    async def run_row_act(task: str, name: str, rid: str, request: Request):
        """The person's action on one row. Body: ``action`` (good, relabel, edit, remove, restore),
        ``label``, ``input`` (for edit), ``rule`` (a sentence added to the label's definition)."""
        import asyncio

        run, _ = seed_box(task, name)
        body = await request.json()
        try:
            out = await asyncio.to_thread(loop_mod.act, run, rid, body.get("action"), body.get("label"), body.get("input"),
                                          body.get("rule"))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {**out, "counts": loop_mod.review_mod.counts(run), "agreement": await asyncio.to_thread(loop_mod.agreement, run),
                "definition_changed": loop_mod.summary(run)["definition"]["changed_since_votes"]}

    @app.get("/api/runs/{task}/{name}/certify", dependencies=[Depends(authorized)])
    def run_certify_get(task: str, name: str):
        run, _ = seed_box(task, name)
        return loop_mod.page_batch(run, loop_mod.tasks.open_batch(run, "certify"))

    @app.post("/api/runs/{task}/{name}/certify", dependencies=[Depends(authorized)])
    def run_certify(task: str, name: str):
        """The open certify batch, or the next: 5 random rows of each open stratum. The first freezes
        the run: its definition, seeds and rows."""
        run, _ = seed_box(task, name)
        if job.busy() and job.state.get("run") == f"{task}/{name}":
            raise HTTPException(409, "wait for the running job to finish")
        try:
            batch = loop_mod.certify_batch(run)
        except (ValueError, SystemExit) as e:
            raise HTTPException(400, str(e))
        if batch is None:
            raise HTTPException(404, "no stratum is open: each is decided, or there are no accepted rows to certify")
        return batch

    @app.post("/api/runs/{task}/{name}/certify/answers", dependencies=[Depends(authorized)])
    async def run_certify_answers(task: str, name: str, request: Request):
        """Submit a certify batch's answers. Body: ``answers``, {row id: {label, note}}."""
        run, _ = seed_box(task, name)
        try:
            return loop_mod.certify_submit(run, (await request.json())["answers"])
        except (KeyError, SystemExit) as e:
            raise HTTPException(400, str(e))

    # ---- Compare -----------------------------------------------------------------------------------
    # The scores table Evaluate shows, and Compare's instances and answers; the student's own vLLM job, which
    # serves the student with its adapters loaded (serve/compare.py).
    from prompt2adapter.serve import compare as compare_mod

    students_ = {}

    def compare_run(spec):
        from prompt2adapter.serve import train as train_mod

        task, _, name = (spec or "").partition("/")
        try:
            return train_mod.run_path(task, name)
        except ValueError:
            raise HTTPException(404, f"no run {spec}")

    def student_for(run):
        items = compare_mod.adapters(run)
        base = items[0]["base"] if items else "granite-4.2-8b"
        model = compare_mod.bases_mod.BASES[base].model
        if model not in students_:
            students_[model] = compare_mod.student_backend(backend.state, model)
        return students_[model], items

    @app.get("/api/compare/runs", dependencies=[Depends(authorized)])
    def compare_runs():
        return compare_mod.runs_with_predictions()

    @app.get("/api/compare/runs/{task}/{name}", dependencies=[Depends(authorized)])
    async def compare_table(task: str, name: str, refresh: bool = False):
        """The scores table, cached until the test set or a prediction file changes; ``refresh`` recomputes."""
        return await asyncio.to_thread(compare_mod.cached_table, compare_run(f"{task}/{name}"), refresh)

    @app.get("/api/compare/student", dependencies=[Depends(authorized)])
    def compare_student(run: str):
        student, items = student_for(compare_run(run))
        return {**student.status(), "model": student.model, "adapters": items, "loaded": student.loaded()}

    @app.post("/api/compare/student/start", dependencies=[Depends(authorized)])
    async def compare_student_start(request: Request):
        student, _ = student_for(compare_run((await request.json())["run"]))
        try:
            return student.start(student.model)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))

    @app.post("/api/compare/student/load", dependencies=[Depends(authorized)])
    async def compare_student_load(request: Request):
        student, items = student_for(compare_run((await request.json())["run"]))
        if not student.healthy():
            raise HTTPException(503, "the student's GPU job is not ready")
        return student.load_adapters(items)

    @app.post("/api/compare/student/stop", dependencies=[Depends(authorized)])
    def compare_student_stop():
        return {model: s.stop() for model, s in students_.items()}

    @app.get("/api/compare/runs/{task}/{name}/instances", dependencies=[Depends(authorized)])
    def compare_instances(task: str, name: str):
        """The run's rows to pick from, by source: what trained, the seeds, the test set."""
        return {"sources": compare_mod.INSTANCE_SOURCES, "rows": compare_mod.instance_list(compare_run(f"{task}/{name}"))}

    @app.get("/api/compare/runs/{task}/{name}/instances/{source}/{rid:path}", dependencies=[Depends(authorized)])
    def compare_instance(task: str, name: str, source: str, rid: str):
        try:
            _, rows = compare_mod.instance_rows(compare_run(f"{task}/{name}"), source)
        except ValueError as e:
            raise HTTPException(400, str(e))
        row = next((r for r in rows if r["id"] == rid), None)
        if row is None:
            raise HTTPException(404, f"no row {rid} in {source}")
        return row

    @app.get("/api/compare/systems", dependencies=[Depends(authorized)])
    async def compare_systems(run: str):
        student, _ = student_for(compare_run(run))
        return await asyncio.to_thread(compare_mod.systems, compare_run(run), student, teachers_)

    @app.post("/api/compare/answer", dependencies=[Depends(authorized)])
    async def compare_answer(request: Request):
        """One system's answer to one instance. Body: ``run``, ``system``, and ``source`` with ``id``,
        or ``row`` (an instance written on the page, checked against the contract)."""
        body = await request.json()
        run = compare_run(body["run"])
        student, _ = student_for(run)
        c = loop_mod.contract_mod.load(run / "contract.yaml")
        if body.get("row") is not None:
            row, why = seeds_mod.clean_input(c, body["row"])
            if row is None:
                raise HTTPException(400, why)
            row = {"id": "written", **row}
        else:
            try:
                _, rows = compare_mod.instance_rows(run, body.get("source", ""))
            except ValueError as e:
                raise HTTPException(400, str(e))
            row = next((r for r in rows if r["id"] == body.get("id")), None)
            if row is None:
                raise HTTPException(404, "no such row")
        system = body.get("system", "")
        if system.startswith("teacher:"):
            b = teachers_.backends.get(system.split(":", 1)[1])
            if b is None or not b.healthy():
                raise HTTPException(503, "that teacher's GPU job is not ready; start the teachers in Generate and annotate")
        elif not student.healthy():
            raise HTTPException(503, "the student's GPU job is not ready")
        try:
            return await compare_mod.answer(run, row, system, student, teachers_)
        except ValueError as e:
            raise HTTPException(400, str(e))

    # ---- Train -------------------------------------------------------------------------------------
    from prompt2adapter.serve import train as train_mod

    def train_run(task, name):
        try:
            return train_mod.run_path(task, name)
        except ValueError as e:
            raise HTTPException(404, str(e))

    @app.get("/api/train/runs", dependencies=[Depends(authorized)])
    def train_runs():
        """Every run with filtered rows, for the Train step's run picker."""
        return train_mod.list_runs()

    @app.get("/api/train/{task}/{name}", dependencies=[Depends(authorized)])
    async def train_status(task: str, name: str, student: str = backend_mod.DEFAULT_MODEL):
        """The run's training rows and each adapter kind's job, with its progress as it trains."""
        import asyncio

        run = train_run(task, name)
        try:
            return await asyncio.to_thread(train_mod.status, run, student)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/train/{task}/{name}/{kind}/cancel", dependencies=[Depends(authorized)])
    async def train_cancel(task: str, name: str, kind: str, request: Request):
        body = await request.json() if await request.body() else {}
        try:
            return train_mod.cancel(train_run(task, name), body.get("student") or backend_mod.DEFAULT_MODEL, kind)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/train/{task}/{name}/{kind}", dependencies=[Depends(authorized)])
    async def train_submit(task: str, name: str, kind: str, request: Request):
        """Queue one adapter kind: transform, train, predict on test. Uncertified rows need the page's
        confirmation, passed as uncertified: true."""
        import asyncio

        run = train_run(task, name)
        body = await request.json() if await request.body() else {}
        student = body.get("student") or backend_mod.DEFAULT_MODEL
        rows = await asyncio.to_thread(train_mod.rows_summary, run)
        if not rows["certified"] and not body.get("uncertified"):
            raise HTTPException(400, "the run's rows are not certified; confirm training on teacher labels")
        if not rows["rows"]:
            raise HTTPException(400, "the run has no rows to train on")
        try:
            await asyncio.to_thread(train_mod.prepare, run, student)
            return await asyncio.to_thread(train_mod.submit, run, student, kind)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))

    # ---- Evaluate ----------------------------------------------------------------------------------
    from prompt2adapter.serve import evaluate as evaluate_mod

    # The prompted baseline's prompt (serve/baseline.py): a template the person writes, starts from
    # the prompt built from the task, or has the header's teacher draft.
    from prompt2adapter.serve import baseline as baseline_mod

    @app.get("/api/evaluate/{task}/{name}/prompt", dependencies=[Depends(authorized)])
    def baseline_get(task: str, name: str):
        """The run's baseline prompt, the one built from the task, the placeholders, and one row as sent."""
        run = train_run(task, name)
        c = loop_mod.contract_mod.load(run / "contract.yaml")
        current = baseline_mod.load(run, c)
        rows = testset_mod.rows(run) or compare_mod.instance_rows(run, "seed")[1]
        return {"prompt": current, "from_task": baseline_mod.default(c), "placeholders": baseline_mod.placeholders(c),
                "preview": baseline_mod.messages(c, rows[0], current) if rows else None}

    @app.post("/api/evaluate/{task}/{name}/prompt", dependencies=[Depends(authorized)])
    async def baseline_set(task: str, name: str, request: Request):
        """Set it. Body: ``source`` (task, written or drafted) and ``text``; or ``reset``."""
        run = train_run(task, name)
        c = loop_mod.contract_mod.load(run / "contract.yaml")
        body = await request.json()
        if body.get("reset"):
            baseline_mod.reset(run)
        else:
            try:
                baseline_mod.save(run, c, body)
            except ValueError as e:
                raise HTTPException(400, str(e))
        return baseline_get(task, name)

    @app.post("/api/evaluate/{task}/{name}/prompt/draft", dependencies=[Depends(authorized)])
    async def baseline_draft(task: str, name: str):
        """A prompt drafted by the header's teacher from the task; returned for the person to edit, not saved."""
        run = train_run(task, name)
        c = loop_mod.contract_mod.load(run / "contract.yaml")
        if not backend.healthy():
            raise HTTPException(503, "the header's teacher is not ready; start it at the top right")
        body = {"model": backend.location()["model"], "max_tokens": 1500,
                "messages": [{"role": "user", "content": baseline_mod.draft_request(c)}],
                "chat_template_kwargs": {"enable_thinking": False}}
        async with httpx.AsyncClient(timeout=600) as client:
            r = await client.post(f"{backend.url}/v1/chat/completions", json=body,
                                  headers={"Authorization": f"Bearer {backend.api_key}"})
        if r.status_code != 200:
            raise HTTPException(502, f"the teacher did not answer: {r.text[:300]}")
        text = (r.json()["choices"][0]["message"].get("content") or "").strip()
        return {"text": text, "model": backend.location()["model"], "problem": baseline_mod.check(c, text)}

    # Recommendations (serve/advice.py): the header's teacher reads what was measured and suggests
    # what to try next. Drafted only when the person asks; the last one is kept with its facts.
    from prompt2adapter.serve import advice as advice_mod

    @app.get("/api/evaluate/{task}/{name}/advice", dependencies=[Depends(authorized)])
    def advice_get(task: str, name: str):
        run = train_run(task, name)
        saved = advice_mod.load(run)
        scored = compare_mod.cached_table(run).get("cached_at")
        return {"advice": saved, "stale": bool(saved and saved["facts"].get("scored_at") != scored)}

    @app.post("/api/evaluate/{task}/{name}/advice", dependencies=[Depends(authorized)])
    async def advice_draft(task: str, name: str):
        run = train_run(task, name)
        c = loop_mod.contract_mod.load(run / "contract.yaml")
        if not backend.healthy():
            raise HTTPException(503, "the header's teacher is not ready; start it at the top right")
        f = await asyncio.to_thread(advice_mod.facts, run)
        if not f["systems"]:
            raise HTTPException(409, "nothing is scored yet; run the systems on the test set first")
        model = backend.location()["model"]
        # The thinking cap (demo/serve_models.yaml, thinking_budget), with room after it for the answer:
        # without a cap, Qwen3.8 27B thought for all 6,000 tokens and never answered.
        budget = backend_mod.thinking_budget()
        body = {"model": model, "max_tokens": budget + 2048, "thinking_token_budget": budget,
                "messages": [{"role": "user", "content": advice_mod.request(c, f)}],
                "chat_template_kwargs": {"enable_thinking": True}}
        async with httpx.AsyncClient(timeout=900) as client:
            r = await client.post(f"{backend.url}/v1/chat/completions", json=body,
                                  headers={"Authorization": f"Bearer {backend.api_key}"})
        if r.status_code != 200:
            raise HTTPException(502, f"the teacher did not answer: {r.text[:300]}")
        text = (r.json()["choices"][0]["message"].get("content") or "").strip()
        if not text:
            raise HTTPException(502, "the teacher's reply was empty; try again")
        return {"advice": advice_mod.save(run, text, model, f), "stale": False}

    @app.get("/api/evaluate/{task}/{name}", dependencies=[Depends(authorized)])
    async def evaluate_status(task: str, name: str, student: str = backend_mod.DEFAULT_MODEL):
        """Each system's job on the run's test set, and the test set."""
        try:
            return await asyncio.to_thread(evaluate_mod.status, train_run(task, name), student)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/evaluate/{task}/{name}/systems/{system}/cancel", dependencies=[Depends(authorized)])
    async def evaluate_cancel(task: str, name: str, system: str, request: Request):
        body = await body_of(request)
        try:
            return evaluate_mod.cancel(train_run(task, name), body.get("student") or backend_mod.DEFAULT_MODEL, system)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/evaluate/{task}/{name}/systems/{system}", dependencies=[Depends(authorized)])
    async def evaluate_submit(task: str, name: str, system: str, request: Request):
        """Queue one system's predictions on the run's test set."""
        body = await body_of(request)
        try:
            return await asyncio.to_thread(evaluate_mod.submit, train_run(task, name),
                                           body.get("student") or backend_mod.DEFAULT_MODEL, system)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))

    @app.get("/static/{name}", dependencies=[Depends(authorized)])
    def static_file(name: str):
        path = STATIC / name
        if not (path.is_file() and path.parent == STATIC):
            raise HTTPException(404, "not found")
        return FileResponse(path)

    return app


def pick_port():
    """A port for this user that stays the same across restarts, so the laptop's bookmark keeps
    working; another free port if someone else holds it. The login node is shared, and a fixed
    port for everyone would collide."""
    for port in (8000 + os.getuid() % 1000, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1",
                    help="the address to listen on; 127.0.0.1 keeps it reachable only through the tunnel")
    ap.add_argument("--port", type=int, help="default: 8000 plus this user's id modulo 1000, or a free port")
    ap.add_argument("--state", type=Path, help=f"state directory (default {backend_mod.DEFAULT_STATE})")
    ap.add_argument("--model", help="the header's teacher; default the last one chosen, else the configured default")
    ap.add_argument("--start-backend", action="store_true", help="queue the vLLM job at startup")
    ap.add_argument("--local", action="store_true",
                    help="every model and job on this machine, instead of SLURM jobs")
    ap.add_argument("--engine", choices=("auto", "mlx", "vllm"), default="auto",
                    help="with --local: mlx (Apple silicon), vllm (one NVIDIA GPU with 80 GB or more, BF16 "
                         "models), or auto: vllm where there is an NVIDIA GPU and vLLM is installed, else mlx")
    a = ap.parse_args(argv)
    import uvicorn

    if a.local:
        from prompt2adapter.serve import local

        local.enable(a.engine)
        print(f"local mode, engine {mode_mod.ENGINE}: {local.where()}, {local.memory_gb():.0f} GB", flush=True)
    # A local server keeps its own state (its token, job records and saved flows), apart from the cluster's.
    state = backend_mod.state_dir(a.state or (backend_mod.DEFAULT_STATE / "local" if a.local else None))
    token = backend_mod.secret(state / "token")
    from prompt2adapter.stages.generation import teachers as teachers_mod
    from prompt2adapter.serve import local

    pool = local.LocalTeacherPool(state) if a.local else backend_mod.TeacherPool(state)
    backend = backend_mod.HeaderTeacher(pool, a.model, loop_models=[t.model for t in teachers_mod.SHORTLIST])
    port = a.port or pick_port()
    where = f"{socket.getfqdn()} {port}\n"

    def listening():
        # Where this server is, for scripts/connect.sh to read over ssh: host and port on one line. Written
        # once uvicorn listens, so a laptop that reads it finds the port open. The header's teacher is
        # queued after, off the startup path, since placing a job can take seconds.
        (state / "server").write_text(where)
        if a.start_backend:
            import threading

            def start():
                # A failure is printed, and the header offers Start.
                try:
                    print(f"backend: {backend.start()}", flush=True)
                except (RuntimeError, ValueError) as e:
                    print(f"backend not started: {e}", flush=True)

            threading.Thread(target=start, daemon=True).start()

    app = create_app(backend, token, on_listening=listening)
    if a.local:
        print(f"prompt2adapter demo, local ({mode_mod.ENGINE}), on http://localhost:{port}/?token={token}")
    else:
        print(f"prompt2adapter demo on {socket.getfqdn()}, {a.host}:{port}")
        print(f"  on the laptop: scripts/connect.sh   (or open http://localhost:{port}/?token=<{state}/token>)")
    if not a.local:
        uvicorn.run(app, host=a.host, port=port, log_level="warning")
        return 0
    # Locally, everything the server started runs on this machine, so it stops with the server: the
    # model servers and the Train and Evaluate jobs. A generation's requests may wait without a timeout,
    # so the server gives them two seconds rather than waiting for them.
    try:
        uvicorn.run(app, host=a.host, port=port, log_level="warning", timeout_graceful_shutdown=2)
    finally:
        n = local.stop_everything(state)
        print(f"stopped {n} model {'server' if n == 1 else 'servers'} and jobs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
