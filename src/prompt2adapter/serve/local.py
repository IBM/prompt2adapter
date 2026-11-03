# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The demo's local mode: models and jobs as processes on this machine instead of SLURM jobs.

``p2a-serve --local`` runs the same page on one machine, with one of two engines (``mode.ENGINE``):
``mlx`` on an Apple silicon laptop, every model at 4 bits; or ``vllm`` on a machine with one NVIDIA
GPU of 80 GB or more, the same BF16 models as on a cluster through ``vllm serve``, with no scheduler. What it replaces is the layer that starts models and jobs:

- ``LocalBackend``: a ``Backend`` whose model is a process on 127.0.0.1, ``serve/mlx_server.py`` or
  ``vllm serve``, instead of a vLLM job. It writes ``backend.json`` as the job does, so ``location``, ``url``,
  ``healthy`` and every caller's HTTP are Backend's own. ``LocalStudent`` is the same with adapters.
- ``run_job`` and ``job_status``: a Train or Evaluate job script as a process, recorded with a job
  id ``local:<pid>``, which ``cluster.job_queue_state`` and ``job_final_state`` read here instead of SLURM.

One machine holds every model, so a model is started only when it fits: ``fits`` counts the
weights' size on disk of every model running against ``memory_gb``, the working set MLX recommends
for this machine or the GPU's memory for vLLM (``P2A_LOCAL_MEMORY_GB`` overrides it).
"""

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from prompt2adapter.serve import backend as backend_mod
from prompt2adapter.stages.paths import REPO_ROOT

PYTHON = Path(sys.executable)
# The model's weights on disk are close to what it takes in memory at 4 bits; a request's KV cache
# and a batch's activations come on top, so a margin is kept.
MARGIN_GB = 4.0


# Teachers kept from thinking here. On a laptop, Granite 4.2 30B thinking before every write and label
# was nearly all of a round's time; the teachers' list (teachers.SHORTLIST) already turns it off, and
# this keeps it off locally if it is turned on there.
NO_THINKING = ("ibm-granite/granite-4.2-30b",)


def enable(engine="auto"):
    """Local mode: models and jobs on this machine, and the teachers in ``NO_THINKING`` without thinking.
    The shortlist is rebuilt in place, since every caller reads ``teachers.SHORTLIST`` and ``BY_MODEL``
    from the module; each row and vote records ``thinking``, so a local run's rows say so. ``engine`` is
    ``mlx``, ``vllm`` or ``auto`` (vLLM where this machine has an NVIDIA GPU, else MLX)."""
    import dataclasses

    from prompt2adapter.serve import mode
    from prompt2adapter.stages.generation import teachers

    mode.LOCAL = True
    mode.ENGINE = mode.detect_engine() if engine == "auto" else engine
    teachers.SHORTLIST = tuple(dataclasses.replace(t, thinking=False) if t.model in NO_THINKING else t
                               for t in teachers.SHORTLIST)
    teachers.BY_MODEL = {t.model: t for t in teachers.SHORTLIST}


def __getattr__(name):
    # ``local.ENABLED`` reads the flag in serve/mode.py, so every module sees one value.
    if name == "ENABLED":
        from prompt2adapter.serve import mode

        return mode.LOCAL
    raise AttributeError(name)


def vllm_engine():
    from prompt2adapter.serve import mode

    return mode.ENGINE == "vllm"


def on_mlx():
    """Local mode on MLX: what is MLX specific (mlx-lm LoRA only, predict --backend mlx, MLX adapters)
    applies; local mode on vLLM runs the same training and prediction as a cluster, as local processes."""
    from prompt2adapter.serve import mode

    return mode.LOCAL and mode.ENGINE == "mlx"


def where():
    """How the page names this machine: "this Mac (MLX)", or "this machine (vLLM, <GPU>)"."""
    return f"this machine (vLLM, {_gpu()[0]})" if vllm_engine() else "this Mac (MLX)"


def _gpu():
    """The first GPU's name and its memory in GB, from nvidia-smi; ("no GPU", 0.0) without one."""
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        name, mib = [x.strip() for x in line.split(",")]
        return name, float(mib) / 1024
    except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
        return "no GPU", 0.0


def memory_gb():
    if os.environ.get("P2A_LOCAL_MEMORY_GB"):
        return float(os.environ["P2A_LOCAL_MEMORY_GB"])
    if vllm_engine():
        return _gpu()[1]
    try:
        import mlx.core as mx

        return mx.device_info()["max_recommended_working_set_size"] / 2 ** 30
    except Exception:  # noqa: BLE001 - no MLX: say so where a model is started
        return 0.0


def model_gb(model):
    """The size of a model's weights in GB, or None when they are not here: its MLX build for ``mlx``,
    its BF16 safetensors in the Hugging Face cache for ``vllm``."""
    from prompt2adapter.pipeline import backends

    if vllm_engine():
        return _cached_gb(model)

    path = backends.mlx_path(model)
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download

        try:
            path = snapshot_download(path, local_files_only=True)
        except Exception:  # noqa: BLE001 - not cached
            return None
    return sum(f.stat().st_size for f in Path(path).glob("*.safetensors")) / 2 ** 30


def _cached_gb(model):
    """A cached model's weights in GB: its index's total size, else its safetensors summed through
    the cache's links. None when it is not cached."""
    path = _snapshot(model)
    if path is None:
        return None
    index = path / "model.safetensors.index.json"
    if index.exists():
        try:
            return json.loads(index.read_text())["metadata"]["total_size"] / 2 ** 30
        except (KeyError, ValueError):
            pass
    files = list(path.glob("*.safetensors"))
    return sum(f.resolve().stat().st_size for f in files) / 2 ** 30 if files else None


def _snapshot(model):
    """The cached snapshot of ``model`` that holds its weights, read from the cache directly, as
    ``backend.cached`` does: a cache copied without ``refs/main`` has no revision to resolve."""
    from huggingface_hub import constants

    root = Path(constants.HF_HUB_CACHE) / f"models--{model.replace('/', '--')}" / "snapshots"
    try:
        found = [d for d in root.iterdir() if any(d.glob("*.safetensors"))]
    except OSError:
        return None
    return max(found, key=lambda d: d.stat().st_mtime) if found else None


def available(model):
    from prompt2adapter.serve import mode

    return mode.available(model)


def _alive(pid):
    """Whether the process runs. A child of this server that has exited is reaped here first: until it
    is, it stays a zombie, which signal 0 still finds."""
    if pid is None:
        return False
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done == pid:
            return False
    except ChildProcessError:
        pass  # not this server's child (started before a restart): signal 0 alone says
    except OSError:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# How long a stopped process has to exit after SIGTERM before it is killed. A model server exits at
# once (mlx_server.main); a training or prediction job may take a moment to unwind.
GRACE_SECONDS = 5


def terminate(pids, grace=GRACE_SECONDS):
    """End each process group in ``pids`` and wait until it is gone: SIGTERM, then SIGKILL after
    ``grace`` seconds. Returns once none is alive, so its memory is free when the caller goes on;
    the page said "stopped" while a model server was still decoding and holding its weights."""
    pids = [p for p in pids if p]
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + grace
    while any(_alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.1)
    for pid in pids:
        if _alive(pid):
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
    deadline = time.monotonic() + 2
    while any(_alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.05)


def _pid(job_id):
    return int(str(job_id).split(":", 1)[1]) if str(job_id).startswith("local:") else None


# ──────────────────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────────────────

_RUNNING = {}


def running_models():
    """{state directory: model} for every local model server alive now."""
    return {d: b.model for d, b in list(_RUNNING.items()) if b.job() and _alive(_pid(b.job()["job_id"]))}


def fits(model, state):
    """``(True, None)`` when ``model`` fits beside the models running now, else ``(False, why)``."""
    need = model_gb(model)
    if need is None:
        if vllm_engine():
            return False, f"{model} is not in the Hugging Face cache vLLM reads here"
        return False, f"{model} has no MLX build on this machine (scripts/convert_mlx.py; see the README)"
    others = {d: m for d, m in running_models().items() if d != str(state)}
    if vllm_engine():
        # Each vLLM server reserves its share at start (gpu_share), weights and vllm_extra_gb, and the
        # shares on one GPU must sum below vLLM's own ceiling.
        need += vllm_extra_gb(model)
        used = sum((model_gb(m) or 0) + vllm_extra_gb(m) for m in others.values())
        budget = VLLM_GPU_CEILING * memory_gb()
        if used + need <= budget:
            return True, None
    else:
        used = sum(model_gb(m) or 0 for m in others.values())
        budget = memory_gb()
        if used + need + MARGIN_GB <= budget:
            return True, None
    names = ", ".join(m.split("/")[-1] for m in others.values()) or "nothing"
    return False, (f"{model.split('/')[-1]} needs about {need:.0f} GB and {names} already hold {used:.0f} GB, "
                   + (f"of the {budget:.0f} GB vLLM may use of this GPU's {memory_gb():.0f} GB; stop one first" if vllm_engine()
                      else f"of the {budget:.0f} GB MLX recommends here; stop one first"))


# On vLLM, what a model needs on the GPU beyond its weights: about 3 GB of activations and CUDA graphs,
# and a KV cache that holds at least one request of the serve script's 32,768 tokens, which vLLM checks
# at start. Measured on an H200: Qwen3.8 27B, whose layers are mostly linear attention, starts with
# 12 GB; Gemma 4 31B needs 15.8 GB of KV cache for one such request, so it gets 24. Granite 4.2 30B
# needs about 8.6 GB, the 8B student about 5.4 and the LoRA buffers.
VLLM_EXTRA_GB = {"google/gemma-4-31B-it": 24.0, "ibm-granite/granite-4.2-30b": 16.0}
VLLM_EXTRA_DEFAULT_GB = 12.0
# vLLM's own ceiling on the shares of one GPU.
VLLM_GPU_CEILING = 0.92


def vllm_extra_gb(model):
    return VLLM_EXTRA_GB.get(model, VLLM_EXTRA_DEFAULT_GB) + (4.0 if "8b" in model.lower() else 0.0)


def gpu_share(model):
    """The share of the GPU's memory a vLLM server for ``model`` asks for (``--gpu-memory-utilization``):
    its weights and vllm_extra_gb, over the GPU's memory, at most 0.9."""
    total = memory_gb() or 1.0
    return min(0.9, ((model_gb(model) or 16.0) + vllm_extra_gb(model)) / total)


def gpu_lock():
    """The file the machine's model servers take turns on the GPU with (``mlx_server.GPU_LOCK``)."""
    return backend_mod.DEFAULT_STATE / "local" / "gpu.lock"


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class LocalBackend(backend_mod.Backend):
    """A model served on this machine by ``serve/mlx_server.py``; Backend's interface, no SLURM."""

    lora: bool = False

    def __post_init__(self):
        _RUNNING[str(self.state)] = self

    def start(self, model=None, skip=()):
        import fcntl

        with open(self.state / "start.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self.status()
            if current["state"] in ("starting", "ready"):
                if not model or model == current.get("model"):
                    return current
                self.stop()
            model = model or self.model
            ok, why = fits(model, self.state)
            if not ok:
                raise RuntimeError(why)
            self.api_key  # the server reads it at start
            (self.state / "backend.json").unlink(missing_ok=True)
            log = REPO_ROOT / "logs" / "serve" / f"local_{backend_mod.teacher_slug(model)}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            env = None
            if vllm_engine():
                # The cluster's serve script, run here rather than queued: the same flags and parser for
                # each model, on 127.0.0.1, with this model's share of the GPU, since vLLM reserves its
                # share at start and the student and a teacher share one GPU.
                args = ["bash", str(backend_mod.SBATCH), model]
                # Not a SLURM job, even inside an interactive allocation: without SLURM_JOB_ID the script records
                # itself as local:<pid>, the id this record holds, so location() matches it.
                env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_JOB_ID")}
                env.update({"P2A_SERVE_STATE": str(self.state), "P2A_SERVE_HOST": "127.0.0.1",
                            "P2A_SERVE_GPU_SHARE": f"{gpu_share(model):.3f}", "P2A_SERVE_LORA": "1" if self.lora else "0"})
            else:
                args = [str(PYTHON), "-m", "prompt2adapter.serve.mlx_server", "--model", model, "--port", str(_free_port()),
                        "--state", str(self.state), "--gpu-lock", str(gpu_lock())] + (["--lora"] if self.lora else [])
            # Appended, so a model server's errors survive its restart.
            with open(log, "a") as out:
                p = subprocess.Popen(args, cwd=REPO_ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                     env=env)
            self.model = model
            self._job_file().write_text(json.dumps({"job_id": f"local:{p.pid}", "model": model, "local": True,
                                                    "log": str(log), "queued_at": time.time(), "lora": self.lora}))
            return self.status()

    def stop(self):
        job = self.job()
        if job and _pid(job["job_id"]):
            terminate([_pid(job["job_id"])])
        self._job_file().unlink(missing_ok=True)
        return {"state": "stopped"}

    def status(self):
        job = self.job()
        if not job:
            return {"state": "stopped"}
        out = {"job_id": job["job_id"], "model": job["model"], "local": True, "node": "this machine" if vllm_engine() else "this Mac",
               "log": job.get("log"), "queued_at": job.get("queued_at"), "now": time.time(),
               "memory_gb": round(model_gb(job["model"]) or 0, 1)}
        if not _alive(_pid(job["job_id"])):
            tail = Path(job["log"]).read_text(errors="replace").splitlines()[-6:] if job.get("log") and Path(job["log"]).exists() else []
            return {**out, "state": "failed", "log_tail": tail}
        loc = self.location()
        if loc:
            out["running_since"] = (self.state / "backend.json").stat().st_mtime
            out["gpu"] = loc.get("gpu")
        return {**out, "state": "ready" if self.healthy() else "starting"}


class LocalTeacherPool(backend_mod.TeacherPool):
    def get(self, model):
        if model not in self.backends:
            self.backends[model] = LocalBackend(backend_mod.state_dir(self.state / "teachers" / backend_mod.teacher_slug(model)),
                                                model)
        return self.backends[model]


@dataclass
class LocalStudent(LocalBackend):
    """Compare's student on this machine: the base, and the run's MLX adapters by name."""

    lora: bool = True

    def load_adapters(self, items):
        import httpx

        from prompt2adapter.serve import compare

        out = {}
        for a in items:
            # MLX serves MLX adapters; local vLLM serves CUDA LoRAs (not aLoRA, which Evaluate scores
            # through transformers).
            if not compare.servable(a):
                out[a["name"]] = ("not served by vLLM: scored in Evaluate only" if vllm_engine()
                                  else "not an MLX adapter: trained with CUDA")
                continue
            r = httpx.post(f"{self.url}/v1/load_lora_adapter", timeout=600, headers={"Authorization": f"Bearer {self.api_key}"},
                           json={"lora_name": a["name"], "lora_path": a["path"]})
            out[a["name"]] = "loaded" if r.status_code == 200 or "already" in r.text.lower() else r.text[:300]
        (self.state / "adapters_loaded.json").write_text(json.dumps({"job_id": (self.job() or {}).get("job_id"), "adapters": out}))
        return out

    def loaded(self):
        path, job = self.state / "adapters_loaded.json", self.job()
        if not (path.exists() and job):
            return {}
        rec = json.loads(path.read_text())
        return rec["adapters"] if str(rec.get("job_id")) == str(job["job_id"]) else {}


def stop_all_models(keep=()):
    """Stop every local model server but those in ``keep`` (state directories), all at once, and wait
    until they are gone: Train and Evaluate need the memory the teachers hold. Returns the models stopped."""
    todo = [b for d, b in list(_RUNNING.items())
            if d not in set(map(str, keep)) and b.status()["state"] in ("starting", "ready")]
    terminate([_pid(b.job()["job_id"]) for b in todo if b.job()])
    for b in todo:
        b._job_file().unlink(missing_ok=True)
    return [b.model for b in todo]


def stop_everything(state):
    """Every model server and local job this machine's demo started, found from the job records under
    ``state`` and the runs, including ones a server before a restart started, ended and waited for.
    Called when the server stops, so nothing it started outlives it."""
    import glob

    records = glob.glob(str(Path(state) / "**" / "job.json"), recursive=True)
    records += glob.glob(str(REPO_ROOT / "runs" / "*" / "*" / "train" / "*" / "*" / "*" / "job.json"))
    records += glob.glob(str(REPO_ROOT / "runs" / "*" / "*" / "evaluate" / "*" / "*.job.json"))
    pids = []
    for path in records:
        try:
            pid = _pid(json.loads(Path(path).read_text()).get("job_id"))
        except (OSError, ValueError):
            continue
        if pid and _alive(pid):
            pids.append(pid)
    terminate(pids)
    for path in glob.glob(str(Path(state) / "**" / "job.json"), recursive=True):
        Path(path).unlink(missing_ok=True)
    return len(pids)


# ──────────────────────────────────────────────────────────────────────────
# Train and Evaluate jobs
# ──────────────────────────────────────────────────────────────────────────

def job_environ():
    """A local job's environment. On vLLM, what scripts/slurm/gpu_job.sbatch gives a cluster job: ./env's
    own CUDA tree as CUDA_HOME, on PATH, and its libraries (``stages/envrun.py``); and no SLURM job id,
    so nothing in the job reads it as running under SLURM."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_JOB_ID")}
    if not vllm_engine():
        return {**env, "P2A_BACKEND": "mlx"}
    from prompt2adapter.stages import envrun

    e = REPO_ROOT / "env"
    env = envrun.environ(str(e), env)
    env["PATH"] = f"{env.get('CUDA_HOME', e / 'cuda')}/bin:{e}/bin:{env.get('PATH', '')}"
    return {**env, "HF_HUB_OFFLINE": "1", "P2A_BACKEND": "vllm"}


def run_job(script, log, need_gb=0.0):
    """Queue a Train or Evaluate job script on this machine; returns its job id, ``local:<pid>``, and
    an empty list (the models stopped are written to its log when its turn comes).

    Local jobs run one at a time: each loads the student, and two or three at once (Evaluate's
    systems, a training beside them) put the machine under memory pressure. The job's process waits
    for ``job.lock`` (``python -m prompt2adapter.serve.local job``), then stops the model servers when
    the student would not fit beside them, then runs the script. Its log says ``--- waiting`` until
    its turn, which ``job_status`` reports as pending, and ends with ``--- exit N``."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    from prompt2adapter.serve import mode

    args = [str(PYTHON), "-m", "prompt2adapter.serve.local", "job", "--script", str(script),
            "--need-gb", str(need_gb), "--state", str(state_root()), "--engine", mode.ENGINE]
    with open(log, "w") as out:
        p = subprocess.Popen(args, cwd=REPO_ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                             env=job_environ())
    return f"local:{p.pid}", []


def state_root():
    """The local server's state directory: its token, job records, the GPU and job locks."""
    return Path(os.environ.get("P2A_SERVE_STATE") or backend_mod.DEFAULT_STATE / "local")


def _recorded_models(state):
    """{pid: model} for every model server the state's job records name that is alive."""
    out = {}
    for path in list(Path(state).glob("teachers/*/job.json")) + list(Path(state).glob("student/job.json")):
        try:
            rec = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        pid = _pid(rec.get("job_id"))
        if pid and _alive(pid):
            out[pid] = rec.get("model")
    return out


def _job_main(argv):
    """``python -m prompt2adapter.serve.local job``: wait for this machine's job turn, make room, run."""
    import argparse
    import fcntl

    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--need-gb", type=float, default=0.0)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--engine", choices=("mlx", "vllm"), default="mlx")
    a = ap.parse_args(argv)
    from prompt2adapter.serve import mode

    # This process measures memory the way its server does.
    mode.LOCAL, mode.ENGINE = True, a.engine
    a.state.mkdir(parents=True, exist_ok=True)
    print(f"--- waiting for the job before it on {'this machine' if vllm_engine() else 'this Mac'}", flush=True)
    with open(a.state / "job.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print("--- turn", flush=True)
        if a.need_gb:
            models = _recorded_models(a.state)
            used = sum(model_gb(m) or 0 for m in models.values())
            if used + a.need_gb + MARGIN_GB > memory_gb():
                terminate(list(models))
                print(f"stopped to make room: {', '.join(m for m in models.values() if m)}", flush=True)
        code = subprocess.run(["bash", a.script], cwd=REPO_ROOT).returncode
        print(f"--- exit {code}", flush=True)
    return code


def job_status(job_id, log):
    """``train._squeue``'s answer for a local job: ``["PENDING", "", reason]`` while it waits its turn,
    ``["RUNNING", "this Mac", ""]`` while it runs, else None; and its final state, ``COMPLETED`` or
    ``FAILED``, from the exit line in its log."""
    try:
        text = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        text = []
    if _alive(_pid(job_id)):
        waiting = next((l for l in text if l.startswith("--- waiting for the job before it on ")), None)
        if waiting and "--- turn" not in text:
            return ["PENDING", "", waiting[4:]], ""
        return ["RUNNING", "this machine" if vllm_engine() else "this Mac", ""], ""
    lines = [l for l in text if l.startswith(("--- exit", "=== exit"))]
    code = lines[-1].split()[-1] if lines else ""
    return None, "COMPLETED" if code == "0" else "FAILED"


def stopped_for(log):
    """The models a local job stopped to make room, from the line its turn wrote in the log."""
    try:
        for line in Path(log).read_text(errors="replace").splitlines():
            if line.startswith("stopped to make room: "):
                return [m for m in line.split(": ", 1)[1].split(", ") if m]
    except OSError:
        pass
    return []


def cancel_job(job_id):
    terminate([_pid(job_id)])


if __name__ == "__main__":
    import sys as _sys

    if _sys.argv[1:2] == ["job"]:
        raise SystemExit(_job_main(_sys.argv[2:]))
    raise SystemExit("usage: python -m prompt2adapter.serve.local job --script S --need-gb G --state D")
