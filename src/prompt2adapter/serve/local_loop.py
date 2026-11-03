# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Generate and annotate in local mode, with one teacher in memory at a time.

On a cluster each teacher is a vLLM job on its own GPU, and ``loop.generate`` has all three write and
label at once, each row labeled as soon as it is written. On one machine the three together leave
too little memory for their KV caches (on a 64 GB Mac they are about 46 GB of the 52 GB MLX
recommends), so here the work goes by teacher:

1. each teacher in turn is started and writes its share of the round; the last one, while it is still
   loaded, labels every row and every seed whose votes are stale;
2. the others, in the reverse order, are started once more each and label every row and stale seed;
3. the votes are joined and the rows enter the review, as at the end of ``loop.generate``.

Each teacher but the last is loaded twice a round and the last once: with three teachers five loads
rather than six. A teacher's label pass needs every row written, so no teacher can label everything on
its first visit except the last writer; five is the fewest that keeps one teacher in memory at a time.
Loading is most of a local round's time (1 to 2 minutes each for the BF16 teachers on one GPU), and a
teacher that is already loaded when the round starts, the header's for instance, is used first and
not loaded again. Rows therefore appear when the round ends rather than one by one. The requests,
records, votes, review states and filters are ``loop``'s own, so a local run's files are a cluster
run's.

``measure_seeds`` and ``relabel`` go the same way. Only the header's teacher may be left loaded
between steps; it is stopped while a teacher works, if the two do not fit together, and started
again at the end.
"""

import asyncio
import collections
import time

import httpx

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import runs
from prompt2adapter.serve import local
from prompt2adapter.serve import loop
from prompt2adapter.serve import review as review_mod
from prompt2adapter.serve import seeds as seeds_mod
from prompt2adapter.stages.generation import teachers, writing

# How long a teacher may take to load before the step gives up; a 4 bit 31B loads in seconds.
LOAD_SECONDS = 300


async def _ready(b, model):
    """Start ``model`` on its backend, alone, and wait until it answers."""
    local.stop_all_models(keep=[b.state])
    b.start(model)
    deadline = time.monotonic() + LOAD_SECONDS
    while time.monotonic() < deadline:
        s = await asyncio.to_thread(b.status)
        if s["state"] == "ready":
            return
        if s["state"] == "failed":
            raise RuntimeError(f"{model} did not start: {' '.join(s.get('log_tail') or [])[-300:]}")
        await asyncio.sleep(2)
    raise RuntimeError(f"{model} did not load in {LOAD_SECONDS} s")


class _Turns:
    """Run steps one teacher at a time, then leave the models as they were: the header's teacher is
    started again if it was running before."""

    def __init__(self, job, teachers_):
        self.job, self.teachers_ = job, teachers_
        self.before = [b for b in teachers_.pool.backends.values() if b.status()["state"] in ("starting", "ready")]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        # One of the teachers loaded before, the header's most likely, is left loaded, or loaded again;
        # the others are started from the page. A teacher that is still loaded is kept, not unloaded
        # and loaded again.
        back = self.before[:1]
        local.stop_all_models(keep=[b.state for b in back])
        for b in back:
            if b.status()["state"] in ("starting", "ready"):
                continue
            try:
                b.start(b.model)
            except RuntimeError:
                pass

    async def use(self, t, what):
        b = self.teachers_.backends[t.model]
        self.job.progress(teacher=t.model, step=what)
        if b.status()["state"] == "ready":
            # Already loaded (the last teacher of a pass, or the header's): nothing to wait for, and
            # stop_all_models in _ready would only stop the others, which are about to be replaced anyway.
            self.job.log(f"{loop.short_model(t.model)}: {what}, already loaded")
            local.stop_all_models(keep=[b.state])
            return
        self.job.log(f"{loop.short_model(t.model)}: loading to {what}")
        await _ready(b, t.model)

    def order(self, shortlist):
        """The shortlist with a teacher already loaded first, so it is used before anything is unloaded."""
        loaded = [t for t in shortlist if self.teachers_.backends[t.model].status()["state"] == "ready"]
        return loaded + [t for t in shortlist if t not in loaded]




async def _label_all(client, c, t, b, rows, progress):
    sem = asyncio.Semaphore(loop.LABEL_CONCURRENCY)

    async def one(r):
        async with sem:
            v = await loop.label_one(client, c, t, b, r)
        progress()
        return v

    return await asyncio.gather(*(one(r) for r in rows))


async def generate(job, run, teachers_, total, mode, seed=0):
    """``loop.generate``, a teacher at a time: each writes its share, then each labels every row."""
    started = time.time()
    c = contract_mod.load(run / "contract.yaml")
    loop.check_open(run)
    if mode not in review_mod.MODES:
        raise ValueError(f"no mode {mode!r}")
    if not seeds_mod.kept(run, c):
        raise ValueError("the seed box has no kept seeds; add some first")
    k = int(loop.meta(run).get("next_round", 1))
    rounds_meta = {**loop.meta(run).get("rounds", {}), str(k): {"mode": mode, "total": total, "started": time.time()}}
    loop.set_meta(run, next_round=k + 1, rounds=rounds_meta)
    where = writing.round_dir(run, k)
    where.mkdir(parents=True, exist_ok=True)
    shortlist = list(teachers.SHORTLIST)
    done = collections.Counter()
    job.progress(phase="generate", round=k, total=total, written=0, labeled=0, failed=0)
    written = []
    stale = _stale_seeds(run, c)
    votes = collections.defaultdict(dict)
    labeled_by = collections.defaultdict(set)

    def finished():
        # A row is labeled once every teacher has voted on it.
        return sum(len(votes[r["id"]]) == len(shortlist) for r in written if r["parsed"])

    async def label_what_it_has_not(t, client):
        b = teachers_.backends[t.model]
        todo = [r for r in [*(r for r in written if r["parsed"]), *stale] if r["id"] not in labeled_by[t.model]]
        if not todo:
            return
        for v in await _label_all(client, c, t, b, todo, lambda: None):
            votes[v["id"]][t.model] = v
            labeled_by[t.model].add(v["id"])
        job.progress(labeled=finished())

    async with _Turns(job, teachers_) as turns, httpx.AsyncClient(timeout=None) as client:
        order = turns.order(shortlist)
        shares = dict(zip([t.model for t in shortlist], loop.shares(total, len(shortlist))))
        for t in order:
            n = shares[t.model]
            if job.stopping():
                break
            await turns.use(t, f"write {n}" + (" and label every row" if t is order[-1] else ""))
            b = teachers_.backends[t.model]
            cfg, params = loop._write_params(run, c, t)
            requests, guidance = writing.write_requests(run, c, t, n, seed, k)
            sem = asyncio.Semaphore(loop.WRITE_CONCURRENCY)

            async def one(i, req):
                async with sem:
                    if job.stopping():
                        done["skipped"] += 1
                        return None
                    reply = await loop.write_one(client, b, req["prompt"], params, seed + i)
                rec = writing.written_records(c, t, [req], [reply], k, guidance, _backend(), str(cfg["version"]), first=i)[0]
                loop._append(where / f"written.{t.slug}.jsonl", rec)
                done["written"] += 1
                done["failed"] += not rec["parsed"]
                job.progress(written=done["written"], failed=done["failed"])
                return rec

            if n:
                written += [r for r in await asyncio.gather(*(one(i, r) for i, r in enumerate(requests))) if r]
            if t is order[-1]:
                # The last writer labels everything while it is loaded, so it is not loaded again.
                await label_what_it_has_not(t, client)
        # Then the others, in the reverse order, each loaded once more to label every row and stale seed.
        for t in reversed(order[:-1]):
            if job.stopping():
                break
            todo = [r for r in written if r["parsed"] and r["id"] not in labeled_by[t.model]]
            if not todo and not stale:
                continue
            await turns.use(t, f"label {len(todo)} rows and {len(stale)} seeds")
            await label_what_it_has_not(t, client)
    rows = [r for r in written if r["parsed"]]
    for rec in rows:
        if len(votes[rec["id"]]) == len(shortlist):
            loop._record_votes(run, where, rec, [votes[rec["id"]][t.model] for t in shortlist], mode, k)
    if stale:
        _save_seed_votes(run, c, [r for r in stale if len(votes[r["id"]]) == len(shortlist)], votes)
    job.progress(phase="filter", labeled=sum(len(votes[r["id"]]) == len(shortlist) for r in rows))
    joined = await asyncio.to_thread(writing.join, run, k)
    # writing.join counts every round's rows (generated.jsonl); this round's are its joined.jsonl.
    joined["rows"] = len(runs.read_jsonl(where / "joined.jsonl"))
    joined["unanimous"] = sum(r["unanimous"] for r in runs.read_jsonl(where / "joined.jsonl"))
    (where / "stream.jsonl").unlink(missing_ok=True)
    report = await asyncio.to_thread(loop.refresh_flags, run, c)
    loop.set_meta(run, votes_under=loop._contract_sha(run))
    loop.record_timing(run, f"round_{k}", started, len(shortlist), size=total, rows=joined["rows"], mode=mode,
                       backend=_backend())
    stopped = f"Stopped after {done['written']} of {total} writes: " if job.stopping() else ""
    job.log(f"{stopped}{joined['rows']} rows labeled by all three, {done['failed']} writes unusable, "
            f"{sum(report['removed'].values())} flagged by the filters.")
    return {"round": k, "rows": joined["rows"], "failed": done["failed"], "flags": report["removed"],
            "stopped": job.stopping(), "not_written": done["skipped"]}


def _backend():
    """What every written row and timing records as its backend: the engine, run locally."""
    return "vllm-local" if local.vllm_engine() else "mlx-local"


def _stale_seeds(run, c):
    sha, current = loop._contract_sha(run), loop.seed_votes(run)
    return [r for r in seeds_mod.kept(run, c)
            if not (r["id"] in current and current[r["id"]]["text_sha"] == seeds_mod.text_sha(c, r)
                    and current[r["id"]]["definition"] == sha)]


def _save_seed_votes(run, c, todo, votes):
    sha, current = loop._contract_sha(run), loop.seed_votes(run)
    for r in todo:
        current[r["id"]] = {"id": r["id"], "text_sha": seeds_mod.text_sha(c, r), "definition": sha,
                            **teachers.vote(votes[r["id"]])}
    keep = {r["id"] for r in seeds_mod.load(run)}
    runs.write_jsonl(run / "seed_votes.jsonl", [v for i, v in sorted(current.items()) if i in keep])


async def _label_rows(job, teachers_, c, rows, phase):
    """Every row labeled by each teacher in turn; {row id: {teacher: vote}}."""
    votes = collections.defaultdict(dict)
    shortlist = list(teachers.SHORTLIST)
    async with _Turns(job, teachers_) as turns, httpx.AsyncClient(timeout=None) as client:
        # A teacher already loaded goes first, so it is not unloaded and loaded again.
        for t in turns.order(shortlist):
            await turns.use(t, f"label {len(rows)}")
            count = [0]

            def progress():
                count[0] += 1
                job.progress(labeled=min(count[0], len(rows)))

            job.progress(phase=phase, total=len(rows), labeled=0)
            for v in await _label_all(client, c, t, teachers_.backends[t.model], rows, progress):
                votes[v["id"]][t.model] = v
    return votes


async def measure_seeds(job, run, teachers_, client=None, quiet=False):
    c = contract_mod.load(run / "contract.yaml")
    todo = _stale_seeds(run, c)
    if not todo:
        job.log("Every seed already has the three teachers' votes under the current definition, so there was nothing to measure.")
        return {"measured": 0}
    votes = await _label_rows(job, teachers_, c, todo, "seeds labeled by all three")
    _save_seed_votes(run, c, todo, votes)
    job.log(f"The three teachers labeled {len(todo)} {'seed' if len(todo) == 1 else 'seeds'}; "
            "the table above compares their labels with yours.")
    return {"measured": len(todo)}


async def relabel(job, run, teachers_):
    started = time.time()
    c = contract_mod.load(run / "contract.yaml")
    loop.check_open(run)
    shortlist = list(teachers.SHORTLIST)
    by_round = {k: [r for p in sorted(writing.round_dir(run, k).glob("written.*.jsonl")) for r in runs.read_jsonl(p) if r["parsed"]]
                for k in loop.round_numbers(run)}
    seeds = seeds_mod.kept(run, c)
    votes = await _label_rows(job, teachers_, c, [r for rows in by_round.values() for r in rows] + seeds, "relabel")
    for k, rows in by_round.items():
        where = writing.round_dir(run, k)
        for t in shortlist:
            runs.write_jsonl(where / f"votes.{t.slug}.jsonl", [votes[r["id"]][t.model] for r in rows if t.model in votes[r["id"]]])
        await asyncio.to_thread(writing.join, run, k)
        review_mod.update_votes(run, runs.read_jsonl(where / "joined.jsonl"))
    (run / "seed_votes.jsonl").unlink(missing_ok=True)
    _save_seed_votes(run, c, seeds, votes)
    await asyncio.to_thread(loop.refresh_flags, run, c)
    loop.set_meta(run, votes_under=loop._contract_sha(run))
    loop.record_timing(run, "relabel", started, len(shortlist), backend=_backend())
    job.log("Every row and seed was labeled again with the new definition.")
    return {"relabeled": True}
