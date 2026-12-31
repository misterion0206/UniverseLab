"""Committed v1 grid checkpoints. Never infer progress from a directory listing."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import plans, writer, retention
from .engine import initial, stepper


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


def _digest(spec, job, attempt, tick, raw):
    header = json.dumps([1, spec.world_id, spec.encoding, job, attempt, tick]).encode()
    return sha256(header + raw).hexdigest()


def recover(db, job):
    run = plans.latest(db, job)
    spec, plan = plans.read_plan(db, job)
    if not 0 <= run.tick <= plan.end:
        raise ValueError("Invalid progress")
    world = spec.to_world()
    folder = directory(db)
    size = int(np.prod(spec.shape_yx))
    rows = db.execute("""SELECT c.tick,c.attempt,c.digest FROM checkpoints c
        JOIN progress p USING(job,attempt,tick)
        WHERE c.job=? AND c.tick BETWEEN 1 AND ? ORDER BY c.tick DESC""", (job, run.tick))
    for base, attempt, digest in rows:
        if not isinstance(digest, str) or len(digest) != 64 or not all(
                c in "0123456789abcdef" for c in digest):
            continue
        try:
            with (folder / (digest + ".bin")).open("rb") as stream:
                raw = stream.read(size + 1)
        except OSError:
            continue
        if len(raw) == size and _digest(spec, job, attempt, base, raw) == digest:
            state = np.frombuffer(raw, dtype=np.uint8).reshape(spec.shape_yx)
            break
    else:
        base = 0
        state = initial(world)
    step = stepper(world)
    for _ in range(base, run.tick):
        state = step(state)
    raw = state.tobytes()
    evidence = db.execute("SELECT attempt,digest FROM retention WHERE job=? AND tick=?",
                          (job, run.tick)).fetchone()
    if evidence and _digest(spec, job, evidence[0], run.tick, raw) != evidence[1]:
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
    state = np.frombuffer(recovered.state, dtype=np.uint8).reshape(spec.shape_yx)
    step = stepper(spec.to_world())
    tick = min(previous.tick + 32, plan.end)
    for _ in range(previous.tick, tick):
        state = step(state)
    raw = state.tobytes()
    digest = _digest(spec, previous.job, previous.attempt, tick, raw)
    folder = directory(db)
    decision = retention.decide(db, folder.parent, previous.job, spec, tick, raw)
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
                         "complete" if tick == plan.end else "chunk", raw)
        boundary("index")
        writer.check(db, lease)
    boundary("commit")
    return result
