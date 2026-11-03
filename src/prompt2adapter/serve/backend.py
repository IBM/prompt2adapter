# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""A model server for the demo: one SLURM job running vLLM on a GPU node.

The demo server runs on a login node with no GPU and starts this job through ``serve/cluster.py``.
The job (``scripts/slurm/vllm_serve.sbatch``) picks a free port and writes ``backend.json`` to the
state directory, which both machines see through the shared file system, so the server learns where
vLLM listens without either side connecting first. vLLM requires the API key in ``api_key``,
written here with mode 600, so another user who finds the port cannot use it.

The states, as ``status()`` reports them: ``stopped`` (no job), ``pending`` (queued), ``starting``
(running, vLLM not yet answering ``/health``), ``ready``, and ``failed`` (the job ended).
"""

import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from prompt2adapter.serve import cluster
from prompt2adapter.stages.paths import ROOT

SBATCH = ROOT / "scripts" / "slurm" / "vllm_serve.sbatch"
DEFAULT_STATE = Path.home() / ".prompt2adapter" / "serve"
MODELS_CONFIG = ROOT / "demo" / "serve_models.yaml"


def _config():
    import yaml

    return yaml.safe_load(MODELS_CONFIG.read_text())


def _here(items):
    """In local mode (``serve/local.py``), only the models with an MLX build on this machine."""
    from prompt2adapter.serve import mode

    return [m for m in items if mode.available(m["model"])] if mode.LOCAL else items


def models():
    """The teachers the header offers and the GPU job serves, from demo/serve_models.yaml."""
    return _here(_config()["teachers"])


def test_writers():
    """The models that may write a test set: the configured test writers, then the teachers."""
    return _here(_config().get("test_writers", [])) + [{**m, "default": False} for m in models()]


def thinking_budget():
    """The cap on a teacher's thinking, in tokens, for the requests the demo server writes itself
    (demo/serve_models.yaml, ``thinking_budget``; 4096 when unset)."""
    return int(_config().get("thinking_budget") or 4096)


def students():
    """The models adapters are trained on, for the Generate step to choose from."""
    return _here(_config()["students"])


DEFAULT_MODEL = next((m for m in models() if m.get("default")), models()[0])["model"]
JOB_NAME = "p2a_serve_vllm"

# An automatically placed job that pends this long on a GPU limit moves to the next placement.
FALLBACK_AFTER_SECONDS = 60
# How long after sbatch a job may still be missing from squeue, so a second start does not read the
# first job as gone and submit another.
SUBMIT_GRACE_SECONDS = 90


def time_limit(kind):
    """The wall clock for a job of ``kind`` (serve, teachers or job), from configs/cluster.yaml."""
    return cluster.Settings.load().time_limits[kind]


def cached(model):
    """Whether ``model`` is in the Hugging Face cache the job reads (HF_HUB_CACHE), since the job runs
    offline. Another user may not share this cache, or may lack read access to it."""
    from huggingface_hub import constants

    snapshots = Path(constants.HF_HUB_CACHE) / f"models--{model.replace('/', '--')}" / "snapshots"
    try:
        return any(any(d.glob("*.safetensors")) for d in snapshots.iterdir())
    except OSError:
        return False


def state_dir(path=None):
    """The state directory, created private to this user."""
    path = Path(path or os.environ.get("P2A_SERVE_STATE") or DEFAULT_STATE)
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def secret(path):
    """A token kept in ``path``, made on first use."""
    if not path.exists():
        path.touch(mode=0o600)
        path.write_text(secrets.token_urlsafe(32))
    return path.read_text().strip()


@dataclass
class Backend:
    state: Path
    model: str = DEFAULT_MODEL
    limit: str = "serve"
    lora: bool = False

    @property
    def api_key(self):
        return secret(self.state / "api_key")

    def _job_file(self):
        return self.state / "job.json"

    def job(self):
        """The job this server started, or None."""
        path = self._job_file()
        return json.loads(path.read_text()) if path.exists() else None

    def location(self):
        """Where vLLM listens, once the job has written it for the current job."""
        path, job = self.state / "backend.json", self.job()
        if not (path.exists() and job):
            return None
        loc = json.loads(path.read_text())
        return loc if str(loc.get("job_id")) == str(job["job_id"]) else None

    @property
    def url(self):
        loc = self.location()
        return f"http://{loc['node']}:{loc['port']}" if loc else None

    def allowed(self):
        """The models this backend may serve."""
        return {m["model"] for m in test_writers()}

    def script(self, model):
        return SBATCH, [model]

    def start(self, model=None, skip=()):
        """Queue the vLLM job, unless one is already queued or running for this model. Asking for a
        different model stops the current job first, since one GPU serves one model.

        Two calls at once (a page retrying while the first is still placing its job) would each
        submit a job and the first would be lost, still holding its GPU; the lock makes the second
        wait and then find the first's job."""
        import fcntl

        with open(self.state / "start.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._start(model, skip)

    def _start(self, model=None, skip=()):
        current = self.status()
        if current["state"] in ("pending", "starting", "ready"):
            if not model or model == current.get("model"):
                return current
            self.stop()
        elif self.job():
            # A job the record names that reads as failed is cancelled before another replaces the
            # record, in case it still runs: once the record names the new job, nothing finds the old.
            self.stop()
        model = model or self.model
        if model not in self.allowed():
            raise ValueError(f"{model} is not in {MODELS_CONFIG.name}")
        self.api_key  # the job reads it at start
        if not cached(model):
            from huggingface_hub import constants

            raise ValueError(f"{model} is not in the model cache the job reads ({constants.HF_HUB_CACHE}); "
                             f"download it there, or set HF_HUB_CACHE to a cache that has it")
        settings = cluster.Settings.load()
        limit = settings.time_limits[self.limit]
        placed = cluster.choose(settings, limit, skip=skip)
        if placed is None:
            raise RuntimeError("no placement in configs/cluster.yaml would take the job; "
                               "python -m prompt2adapter.serve.cluster shows each and why")
        script, args = self.script(model)
        env = {"P2A_SERVE_STATE": self.state, **({"P2A_SERVE_LORA": 1} if self.lora else {})}
        job_id, record = cluster.submit(script, args, time_limit=limit, placement=placed["placement"], env=env,
                                        settings=settings, log=ROOT / "logs" / "serve" / f"{JOB_NAME}_%j.log")
        record.update(estimated_start=placed["estimated_start"], considered=placed["considered"],
                      auto=len(settings.placements) > 1, tried=[*map(list, skip), placed["placement"].key()],
                      model=model, lora=self.lora)
        self._job_file().write_text(json.dumps(record))
        return self.status()

    def _fall_back(self, job, reason):
        """Move an automatically placed job stuck on a GPU limit to the next placement not yet tried."""
        if not job.get("auto") or reason not in cluster.GPU_LIMIT_REASONS:
            return None
        if time.time() - job.get("queued_at", time.time()) < FALLBACK_AFTER_SECONDS:
            return None
        tried = job.get("tried") or []
        if cluster.choose(time_limit=time_limit(self.limit), skip=tried) is None:
            return None
        cluster.cancel(job["job_id"])
        self._job_file().unlink(missing_ok=True)
        return self._start(job["model"], skip=tried)

    def stop(self):
        job = self.job()
        if job:
            cluster.cancel(job["job_id"])
            self._job_file().unlink(missing_ok=True)
        return {"state": "stopped"}

    def healthy(self, timeout=2.0):
        url = self.url
        if not url:
            return False
        try:
            return httpx.get(f"{url}/health", timeout=timeout).status_code == 200
        except httpx.HTTPError:
            return False

    def status(self):
        job = self.job()
        if not job:
            return {"state": "stopped"}
        out = {"job_id": job["job_id"], "model": job["model"], "account": job.get("account"),
               "partition": job.get("partition"), "qos": job.get("qos"),
               "gpu_type": job.get("gpu_type"), "estimated_start": job.get("estimated_start"),
               "log": str(ROOT / "logs" / "serve" / f"{JOB_NAME}_{job['job_id']}.log"),
               # For the page's elapsed times: when the job was queued, and the server's clock, so a
               # laptop whose clock differs still counts from the same moment.
               "queued_at": job.get("queued_at"), "now": time.time()}
        queued = cluster.state(job["job_id"])
        if queued is None and time.time() - job.get("queued_at", 0) < SUBMIT_GRACE_SECONDS:
            # Just submitted: squeue may not list it yet, and calling it failed would start another.
            cluster.forget(job["job_id"])
            return {**out, "state": "pending", "reason": "just submitted"}
        if queued is None:
            return {**out, "state": "failed"}
        slurm, node, reason = queued
        if slurm == "PENDING":
            moved = self._fall_back(job, reason)
            return moved or {**out, "state": "pending", "reason": reason}
        loc = self.location()
        if loc:
            # The job writes backend.json as it starts, before vLLM loads the model.
            out["running_since"] = (self.state / "backend.json").stat().st_mtime
        if loc and loc.get("gpu"):
            # "NVIDIA H200, 143771 MiB", as nvidia-smi names the GPU the job landed on.
            out["gpu"] = loc["gpu"]
        # When squeue could not answer, the job's node comes from what the job itself wrote.
        out["node"] = node or (loc or {}).get("node", "")
        return {**out, "state": "ready" if self.healthy() else "starting"}


# ──────────────────────────────────────────────────────────────────────────
# One job per teacher model, shared by the header and the loop
# ──────────────────────────────────────────────────────────────────────────

def teacher_slug(model):
    return model.replace("/", "__")


class TeacherPool:
    """One Backend per teacher model, under ``<state>/teachers/<slug>/``, shared by the header's
    teacher (the task page's samples, Try the model) and the Generate and annotate loop's three. The
    header and the loop use the one job for a model. Every job asks for the teachers' time limit, since
    the loop may use any of them."""

    def __init__(self, state):
        self.state = Path(state)
        self.backends = {}

    def get(self, model):
        if model not in self.backends:
            self.backends[model] = Backend(state_dir(self.state / "teachers" / teacher_slug(model)), model,
                                           limit="teachers")
        return self.backends[model]


class HeaderTeacher:
    """The header's teacher: the pool's backend for the model chosen in the header. Starting another
    model points the header at that model's job and starts it if needed; it never stops the one shown
    before, which the loop may be using. ``in_loop`` says whether the loop uses the shown model."""

    def __init__(self, pool, model=None, loop_models=()):
        self.pool, self.loop_models = pool, set(loop_models)
        self._choice = pool.state / "header_model"
        if model or not self._choice.exists():
            self._choice.write_text(model or DEFAULT_MODEL)

    @property
    def model(self):
        return self._choice.read_text().strip()

    @property
    def backend(self):
        return self.pool.get(self.model)

    @property
    def state(self):
        # Flows and other per user files live in the server's state directory, not a teacher's.
        return self.pool.state

    def start(self, model=None):
        if model:
            if model not in {m["model"] for m in models()}:
                raise ValueError(f"{model} is not in {MODELS_CONFIG.name}")
            self._choice.write_text(model)
        return self.backend.start(self.model)

    def stop(self):
        """Stop the shown teacher's job, unless the loop uses it and ``force`` was not given; see app.py."""
        return self.backend.stop()

    def status(self):
        s = self.backend.status()
        return {**s, "model": s.get("model") or self.model, "in_loop": self.model in self.loop_models}

    # The calls the server makes of the header's teacher, passed to the shown model's backend.
    def healthy(self, timeout=2.0):
        return self.backend.healthy(timeout)

    def location(self):
        return self.backend.location()

    @property
    def url(self):
        return self.backend.url

    @property
    def api_key(self):
        return self.backend.api_key
