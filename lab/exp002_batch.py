"""Linux-only EXP-002 batch ledger. Use a dedicated local directory."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from time import monotonic, process_time

import numpy as np

from .exp002 import PANEL, frozen_cases, measure
from .world_spec import WorldSpec

FREEZE = "9154270804fda7b26c53082731b4ba53c80f4241"
DESIGN = "5da87f16d60c0a1e0ff9497d6253a116252901027ba27477081a7d50cf27b86a"


def preflight():
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12) or np.__version__ != "2.3.5":
        raise RuntimeError("Use the registered Linux Python/NumPy environment")
    doc = PANEL.with_suffix(".md").with_name("002.md").read_bytes()
    if sha256(doc).hexdigest() != DESIGN:
        raise ValueError("Registration mismatch")
    root = PANEL.parents[2]
    files = re.findall(r"^([0-9a-f]{64})  (\S+)$", doc.decode(), re.M)
    if len(files) != 7:
        raise ValueError("Missing source fingerprints")
    for expected, name in files:
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed source {name}")
    return frozen_cases()


def initialize(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS attempts(
        id INTEGER PRIMARY KEY, phase TEXT, key TEXT, status TEXT, detail TEXT,
        cpu REAL, elapsed REAL, peak INTEGER, freeze TEXT);
    CREATE UNIQUE INDEX IF NOT EXISTS once_per_case ON attempts(phase,key) WHERE status='done';
    CREATE TABLE IF NOT EXISTS observations(
        key TEXT PRIMARY KEY, record TEXT NOT NULL, stream BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS checks(key TEXT PRIMARY KEY, report TEXT NOT NULL);
    """)
    if db.execute("SELECT 1 FROM attempts WHERE status='running' OR freeze<>?", (FREEZE,)).fetchone():
        raise RuntimeError("Unaccounted attempt or inconsistent registration")


def read_observation(db, key):
    record, stream = db.execute("SELECT record,stream FROM observations WHERE key=?", (key,)).fetchone()
    record = json.loads(record)
    if len(stream) != 4097 * 32 or sha256(stream).hexdigest() != record["stream_sha256"]:
        raise ValueError("Invalid stored digest stream")
    return record, stream


def run(folder, phase="observe", verify=None):
    import fcntl
    import resource

    cpu_start, wall_start = process_time(), monotonic()
    os.nice(5)
    rows = preflight()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock, closing(sqlite3.connect(folder / "ledger.db")) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initialize(db)
        cpu, wall = db.execute("SELECT coalesce(sum(cpu),0),coalesce(sum(elapsed),0) FROM attempts").fetchone()
        if phase not in ("observe", "verify") or (phase == "verify") != (verify is not None):
            raise ValueError("Invalid phase")

        def peak():
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

        def guard():
            if (folder / "pause").exists():
                raise RuntimeError("Paused")
            if cpu + process_time() - cpu_start >= 2400 or wall + monotonic() - wall_start >= 7200:
                raise RuntimeError("Time budget reached")
            if peak() >= 256 * 1024**2:
                raise RuntimeError("Memory budget reached")

        last_cpu, last_wall = cpu_start, wall_start
        for pos, row in enumerate(rows, 1):
            key = row["case"]
            if db.execute("SELECT 1 FROM attempts WHERE key=? AND phase=? AND status='done'",
                          (key, phase)).fetchone():
                read_observation(db, key)
                continue
            with db:
                ident = db.execute("""INSERT INTO attempts(phase,key,status,freeze)
                                      VALUES(?,?,'running',?)""", (phase, key, FREEZE)).lastrowid

            def finish(status, detail):
                db.execute("""UPDATE attempts SET status=?,detail=?,cpu=?,elapsed=?,peak=?
                              WHERE id=?""", (status, detail, process_time()-last_cpu,
                                              monotonic()-last_wall, peak(), ident))

            try:
                guard()
                used = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
                if used > 508 * 1024**2 or shutil.disk_usage(folder).free < 2**31 + 4 * 1024**2:
                    raise RuntimeError("Storage budget reached")
                with db:
                    if phase == "observe":
                        spec = WorldSpec.from_legacy(row["rule"], row["seed"], engine_version="1")
                        record, stream = measure(spec, guard)
                        db.execute("INSERT INTO observations VALUES(?,?,?)", (key, json.dumps(record), stream))
                        read_observation(db, key)
                    else:
                        report = verify(row, *read_observation(db, key), guard)
                        db.execute("INSERT INTO checks VALUES(?,?)", (key, json.dumps(report)))
                    guard()
                    finish("done", "reached-4096" if phase == "observe" else "checked")
            except BaseException as error:
                with db:
                    finish("stopped", f"{type(error).__name__}: {error}")
                raise
            last_cpu, last_wall = process_time(), monotonic()
            if pos % 16 == 0:
                print(phase, pos, key, round(last_cpu-cpu_start, 2), peak(), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
