"""Committed checkpoints for any registered family. Never infer progress from a directory listing."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import plans, writer, retention, worlds


@dataclass(frozen=True)
class Recovery:
    run: plans.RunRecord
    base: int
    state: bytes


def initialize(db):
    plans.initialize(db)
    writer.initialize(db)
    retention.initialize(db)
    db.execute("""CREATE TABLE IF NOT EXISTS checkpoints(
        job TEXT NOT NULL REFERENCES observations(job), attempt INTEGER NOT NULL,
        tick INTEGER NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(job,tick))""")


def directory(db):
    path = db.execute("PRAGMA database_list").fetchone()[2]
    if not path:
        raise ValueError("File database required")
    return Path(path).parent / "checkpoints"


def _digest(law, job, attempt, tick, raw):
    header = json.dumps([1, law.spec.world_id, law.encoding, job, attempt, tick]).encode()
    return sha256(header + raw).hexdigest()


def nearest(db, job, law, tick):
    """Last intact committed state at or before tick. Birth when none is left."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='checkpoints'").fetchone():
        return 0, law.initial()
    folder = directory(db)
    rows = db.execute("""SELECT c.tick,c.attempt,c.digest FROM checkpoints c
        JOIN progress p USING(job,attempt,tick)
        WHERE c.job=? AND c.tick BETWEEN 1 AND ? ORDER BY c.tick DESC""", (job, tick))
    for base, attempt, digest in rows:
        if not isinstance(digest, str) or len(digest) != 64 or not all(
                c in "0123456789abcdef" for c in digest):
            continue
        try:
            with (folder / (digest + ".bin")).open("rb") as stream:
                raw = stream.read(law.size + 1)
        except OSError:
            continue
        if len(raw) == law.size and _digest(law, job, attempt, base, raw) == digest:
            return base, law.decode(raw)
    return 0, law.initial()


def recover(db, job):
    run = plans.latest(db, job)
    spec, plan = plans.read_plan(db, job)
    if not 0 <= run.tick <= plan.end:
        raise ValueError("Invalid progress")
    law = worlds.law(spec)
    base, state = nearest(db, job, law, run.tick)
    for _ in range(base, run.tick):
        state = law.step(state)
    raw = law.encode(state)
    evidence = db.execute("SELECT attempt,digest FROM retention WHERE job=? AND tick=?",
                          (job, run.tick)).fetchone()
    if evidence and _digest(law, job, evidence[0], run.tick, raw) != evidence[1]:
        raise ValueError("Recovered state differs from committed evidence")
    return Recovery(run, base, raw)


def commit_chunk(db, previous, *, lease, boundary=lambda phase: None):
    """Execute at most 32 transitions. Boundary hook is for fault injection."""
    if db.in_transaction:
        raise ValueError("Dedicated connection required")
    writer.check(db, lease)
    started = time.process_time_ns()
    spec, plan = plans.read_plan(db, previous.job)
    recovered = recover(db, previous.job)
    if recovered.run != previous or previous.tick >= plan.end:
        raise ValueError("Stale or completed run")
    law = worlds.law(spec)
    state = law.decode(recovered.state)
    tick = min(previous.tick + 32, plan.end)
    for _ in range(previous.tick, tick):
        state = law.step(state)
    raw = law.encode(state)
    digest = _digest(law, previous.job, previous.attempt, tick, raw)
    folder = directory(db)
    # A killed writer leaves its unfinished file behind, which would use up the capacity.
    writer.check(db, lease)
    for stray in folder.glob("tmp*.tmp"):
        try:
            stray.unlink()
        except OSError:
            pass  # Still open elsewhere. Try again at the next chunk.
    decision = retention.decide(db, folder.parent, previous.job, law, tick, raw)
    if decision.tier == "D":
        folder.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as stream:
            stream.write(raw)
            boundary("write")
            stream.flush()
            os.fsync(stream.fileno())
            boundary("sync")
        target = folder / (digest + ".bin")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if plans.latest(db, previous.job) != previous:
            raise ValueError("Stale run")
        writer.check(db, lease)
        if decision.tier == "D":
            os.replace(stream.name, target)
            boundary("rename")
            with target.open("rb") as saved:
                if saved.read(len(raw) + 1) != raw:
                    raise ValueError("Checkpoint verification failed")
        result = plans._record(db, previous.job, previous.attempt, tick)
        if decision.tier == "D":
            db.execute("INSERT INTO checkpoints VALUES(?,?,?,?)",
                       (result.job, result.attempt, tick, digest))
        retention.record(db, result, digest, decision, time.process_time_ns() - started,
                         "complete" if tick == plan.end else "chunk", raw,
                         law.active(state))
        boundary("index")
        writer.check(db, lease)
    boundary("commit")
    return result
