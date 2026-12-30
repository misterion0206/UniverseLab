"""Single local worker. Each committed checkpoint is a bounded restart unit."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import time

import numpy as np
import psutil

from .engine import END, H, W, VERSION, World, initial, replay, stepper
from .research import observe, propose, research_card

GiB = 1024 ** 3


def connect(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "lab.sqlite3", timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS jobs(
        id INTEGER PRIMARY KEY, rule TEXT, seed INTEGER, engine TEXT, source TEXT,
        state TEXT DEFAULT 'queued', tick INTEGER DEFAULT 0, digest TEXT,
        tier TEXT, report TEXT, created INTEGER, elapsed REAL DEFAULT 0);
    CREATE TRIGGER IF NOT EXISTS immutable BEFORE UPDATE OF rule,seed,engine ON jobs
        BEGIN SELECT RAISE(ABORT,'Immutable world'); END;
    """)
    return db


def enqueue(db, rule, source, seed=None):
    world = World(rule, seed if seed is not None else 1 + secrets.randbelow(2**32-1))
    with db:
        return db.execute("INSERT INTO jobs(rule,seed,engine,source,created) VALUES(?,?,?,?,?)",
                          (world.rule, world.seed, VERSION, source, int(time.time()))).lastrowid


def fingerprint(row, tick, raw):
    prefix = f"{row['id']}:{row['rule']}:{row['seed']}:{VERSION}:{tick}:"
    return hashlib.sha256(prefix.encode() + raw).hexdigest()


def restore(root, row, world):
    tick = row["tick"]
    if tick:
        try:
            raw = (root / f"{row['id']}-{tick}.bin").read_bytes()
            if len(raw) == W*H and fingerprint(row, tick, raw) == row["digest"]:
                return np.frombuffer(raw, dtype=np.uint8).reshape(H, W)
        except OSError:
            pass
        # A crash can leave a missing or partial file. Replay only committed steps.
        return list(replay(world, tick))[-1]
    return initial(world)


def chunk(db, root):
    """Return False on empty queue. Only the worker calls this function."""
    row = db.execute("""SELECT * FROM jobs WHERE state IN ('queued','running')
                      AND engine=? ORDER BY id LIMIT 1""", (VERSION,)).fetchone()
    if not row:
        return False
    start = time.perf_counter()
    world = World(row["rule"], row["seed"])
    a = restore(root, row, world)
    advance = stepper(world)
    tick = min(row["tick"] + 32, END)
    for _ in range(row["tick"], tick):
        a = advance(a)
    raw = a.tobytes()
    digest = fingerprint(row, tick, raw)
    key = row["id"]
    status, tier, report = "running", None, None
    if tick == END:
        frames = list(replay(world))
        if not np.array_equal(a, frames[-1]):
            raise RuntimeError("Checkpoint verification failed")
        stats = observe(frames)
        tier = "B" if stats["period"] == 1 else "C" if stats["period"] else "D"
        report = json.dumps({**stats, "card": research_card(stats)}, ensure_ascii=False)
        status = "done"
    target = root / f"{key}-{tick}.bin"
    if tier not in ("B", "C"):
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(target)
    with db:
        db.execute("""UPDATE jobs SET state=?, tick=?, digest=?, tier=?, report=?,
                   elapsed=elapsed+? WHERE id=?""",
                   (status, tick, digest, tier, report, time.perf_counter()-start, key))
    (root / f"{key}-{row['tick']}.bin").unlink(missing_ok=True)
    return True


def pressure(root):
    if shutil.disk_usage(root).free < 30*GiB:
        return "disk"
    if psutil.virtual_memory().available < 2*GiB:
        return "memory"
    if psutil.cpu_percent() > 80:
        return "cpu"
    return ""


def worker(directory, stop):
    root = Path(directory)
    db = connect(root)
    try:
        proc = psutil.Process()
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except (psutil.Error, OSError):
        pass
    while not stop.is_set():
        try:
            if pressure(root) or (root / "pause").exists():
                stop.wait(5)
                continue
            if not chunk(db, root):
                files = sum(f.stat().st_size for f in root.iterdir() if f.is_file())
                if files < 20*GiB:
                    enqueue(db, *propose(os.getenv("UNIVERSELAB_MODEL")))
                    stop.wait(0.1)
                else:
                    stop.wait(30)
            else:
                stop.wait(10 if not db.execute("SELECT 1 FROM jobs WHERE state='running'").fetchone() else 0.4)
        except (OSError, sqlite3.Error) as exc:
            print("Worker deferred:", exc, flush=True)
            stop.wait(30)
    db.close()
