# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""SLURM for the demo's GPU jobs: where a job goes, submitting it, and its state.

Every setting comes from ``configs/cluster.yaml`` (copied from ``configs/cluster.example.yaml``;
``P2A_CLUSTER_CONFIG`` names another file), so nothing here is specific to one cluster. A job asks
for one GPU of ``gpu_type`` with the configured account, partition, QOS, memory and CPUs. When the
config lists ``placements``, the one ``sbatch --test-only`` estimates will start soonest is used.
"""

import concurrent.futures
import datetime
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from prompt2adapter.stages.paths import ROOT

CONFIG = ROOT / "configs" / "cluster.yaml"
EXAMPLE = ROOT / "configs" / "cluster.example.yaml"
# squeue can take seconds on a busy cluster, and the page asks for status every few seconds.
CACHE_SECONDS = 15
# Pending reasons that mean a GPU limit rather than a queue, after which an automatically placed job
# may move to another placement.
GPU_LIMIT_REASONS = ("QOSGrpGRES", "QOSMaxGRESPerUser", "AssocGrpGRES", "AssocMaxGRESPerJob")
TIMEOUT = 60


@dataclass(frozen=True)
class Placement:
    account: str = ""
    partition: str = ""
    qos: str = ""

    @property
    def name(self):
        return " / ".join(p for p in (self.partition, self.qos) if p) or "default partition"

    def flags(self):
        return [f"--{k}={v}" for k, v in (("account", self.account), ("partition", self.partition), ("qos", self.qos)) if v]

    def key(self):
        return [self.account, self.partition, self.qos]


@dataclass
class Settings:
    placements: list
    gpu_type: str = ""
    cpus_per_task: int = 16
    memory: str = "160G"
    time_limits: dict = field(default_factory=dict)
    exclude: str = ""
    extra_flags: list = field(default_factory=list)

    @classmethod
    def load(cls, path=None):
        import yaml

        path = Path(path or os.environ.get("P2A_CLUSTER_CONFIG") or CONFIG)
        cfg = yaml.safe_load(path.read_text()) if path.exists() else {}
        cfg = cfg or {}
        top = {k: str(cfg.get(k) or "") for k in ("account", "partition", "qos")}
        placements = [Placement(**{**top, **{k: str(v or "") for k, v in p.items() if k in top}})
                      for p in cfg.get("placements") or []] or [Placement(**top)]
        return cls(placements=placements, gpu_type=str(cfg.get("gpu_type") or ""),
                   cpus_per_task=int(cfg.get("cpus_per_task") or 16), memory=str(cfg.get("memory") or "160G"),
                   time_limits={"serve": "03:00:00", "teachers": "06:00:00", "job": "06:00:00",
                                **(cfg.get("time_limits") or {})},
                   exclude=str(cfg.get("exclude") or ""), extra_flags=list(cfg.get("extra_flags") or []))

    def gres(self):
        return f"--gres=gpu:{self.gpu_type}:1" if self.gpu_type else "--gres=gpu:1"

    def resources(self, time_limit):
        out = [self.gres(), f"--cpus-per-task={self.cpus_per_task}", f"--mem={self.memory}", f"--time={time_limit}"]
        if self.exclude:
            out.append(f"--exclude={self.exclude}")
        return out + self.extra_flags


def available():
    """Whether this machine can submit SLURM jobs."""
    import shutil

    return shutil.which("sbatch") is not None


def _run(args, timeout=TIMEOUT):
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return ""
    return out.stdout + out.stderr


def estimate(settings, placement, time_limit):
    """When sbatch says a job would start on ``placement``, or why it would not."""
    text = _run(["sbatch", "--test-only", *placement.flags(), *settings.resources(time_limit), "--wrap", "true"])
    m = re.search(r"to start at (\S+)", text)
    if m:
        return datetime.datetime.fromisoformat(m.group(1)), None
    err = re.search(r"error: ([^\n]+)", text)
    return None, (err.group(1).strip() if err else "no estimate")


def choose(settings=None, time_limit="03:00:00", skip=()):
    """The placement to submit to, as ``{"placement", "estimated_start", "considered"}``, or None when
    no placement not in ``skip`` would take the job. With one placement, it is used without asking."""
    settings = settings or Settings.load()
    todo = [p for p in settings.placements if p.key() not in [list(s) for s in skip]]
    if not todo:
        return None
    if len(settings.placements) == 1:
        return {"placement": todo[0], "estimated_start": None, "considered": []}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda p: estimate(settings, p, time_limit), todo))
    considered = [{"placement": p.name, "account": p.account, "estimated_start": s.isoformat() if s else why}
                  for p, (s, why) in zip(todo, results)]
    usable = sorted(((s, i) for i, (s, _) in enumerate(results) if s), key=lambda x: x[0])
    if not usable:
        return None
    start, i = usable[0]
    return {"placement": todo[i], "estimated_start": start.isoformat(), "considered": considered}


def submit(script, args=(), *, time_limit, name=None, log=None, env=None, placement=None, settings=None, cwd=ROOT):
    """``sbatch`` one job; returns ``(job_id, record)``, the record for the caller's job file."""
    settings = settings or Settings.load()
    placed = {"placement": placement, "estimated_start": None} if placement else choose(settings, time_limit)
    if placed is None:
        raise RuntimeError("no placement in configs/cluster.yaml would take the job (sbatch --test-only said why)")
    p = placed["placement"]
    cmd = ["sbatch", "--parsable", *p.flags(), *settings.resources(time_limit)]
    if name:
        cmd.append(f"--job-name={name}")
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        cmd.append(f"--output={log}")
    if env:
        cmd.append("--export=ALL," + ",".join(f"{k}={v}" for k, v in env.items()))
    out = subprocess.run([*cmd, str(script), *map(str, args)], cwd=cwd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"sbatch failed: {out.stderr.strip()}")
    job_id = out.stdout.strip().split(";")[0]
    return job_id, {"job_id": job_id, "queue": p.name, "account": p.account, "partition": p.partition, "qos": p.qos,
                    "gpu_type": settings.gpu_type, "estimated_start": placed["estimated_start"],
                    "considered": placed.get("considered", []), "auto": placement is None and len(settings.placements) > 1,
                    "tried": [p.key()], "submitted": time.time(), "queued_at": time.time()}


_cache = {}


def state(job_id):
    """``[state, node, reason]`` while the job is in the queue, else None. Cached for CACHE_SECONDS."""
    hit = _cache.get(job_id)
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    try:
        line = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%T|%N|%r"], capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except subprocess.TimeoutExpired:
        return hit[1] if hit else ["UNKNOWN", "", "squeue timed out"]
    value = line.split("|") if line else None
    _cache[job_id] = (time.time(), value)
    return value


def final_state(job_id):
    """The state ``sacct`` records for a finished job (``COMPLETED``, ``FAILED`` and so on), or ""."""
    out = _run(["sacct", "-n", "-X", "-P", "-j", str(job_id), "-o", "State"], timeout=30).strip()
    return out.splitlines()[0].split()[0] if out else ""


def cancel(job_id):
    subprocess.run(["scancel", str(job_id)], capture_output=True, text=True)
    forget(job_id)


def forget(job_id=None):
    if job_id is None:
        _cache.clear()
    else:
        _cache.pop(job_id, None)


def main():
    """Print where a job would go: ``python -m prompt2adapter.serve.cluster``."""
    import json

    s = Settings.load()
    print(json.dumps({"config": str(Path(os.environ.get("P2A_CLUSTER_CONFIG") or CONFIG)),
                      "resources": s.resources(s.time_limits["serve"]),
                      "placements": [p.flags() for p in s.placements]}, indent=1))
    if available() and len(s.placements) > 1:
        for p in s.placements:
            print(p.name, estimate(s, p, s.time_limits["serve"]))


if __name__ == "__main__":
    main()


# ──────────────────────────────────────────────────────────────────────────
# Train and Evaluate jobs: one script on one GPU, on SLURM or on this machine
# ──────────────────────────────────────────────────────────────────────────

JOB_SCRIPT = ROOT / "scripts" / "slurm" / "gpu_job.sbatch"


def submit_job(script, name, log):
    """Queue a Train or Evaluate job script on SLURM; returns the record for its job file."""
    settings = Settings.load()
    job_id, record = submit(JOB_SCRIPT, ["bash", script], time_limit=settings.time_limits["job"], name=name, log=log,
                            settings=settings)
    record["log"] = str(log).replace("%j", job_id)
    return record


def job_queue_state(job_id, log=None):
    """``[state, node, reason]`` while a Train or Evaluate job is queued or running, else None."""
    if str(job_id).startswith("local:"):
        from prompt2adapter.serve import local

        return local.job_status(job_id, log)[0]
    return state(job_id)


def job_final_state(job_id, log=None):
    if str(job_id).startswith("local:"):
        from prompt2adapter.serve import local

        return local.job_status(job_id, log)[1]
    return final_state(job_id)


def cancel_job(job_id):
    if str(job_id).startswith("local:"):
        from prompt2adapter.serve import local

        local.cancel_job(job_id)
    else:
        cancel(job_id)
