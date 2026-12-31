"""EXP-003 batch ledger: budget, order, storage and checks. Never changes a measurement.

python -m lab.exp003_batch FOLDER observe|verify|status
Create FOLDER/pause to stop. Run the same command again to resume.
"""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from time import monotonic, process_time, sleep

import numpy as np
import psutil

from .calibration import scalar_step
from .density import DensityWorld
from .exp003 import CUTOFFS, END, PANEL, encode, measure, pilot_initial, verify

ROOT = PANEL.parents[2]
DESIGN = PANEL.with_name("003.md")
GiB, MiB = 1024**3, 1024**2
CPU_BUDGET, WALL_BUDGET = 1200, 7200
# One case never exceeds this, so a lost attempt can be charged an upper bound.
CASE_CPU, CASE_WALL = 20, 120
MEMORY, STORAGE, CELL_STEPS = 256 * MiB, 128 * MiB, 64


class Stopped(RuntimeError):
    """Retryable stop. No observation is kept from this attempt."""


def fingerprints(document):
    return {name: digest for digest, name in
            re.findall(r"^([0-9a-f]{64})  (\S+)$", document.decode("utf-8"), re.M)}


def preflight():
    """Return formal cases and the design digest, only from a committed, unchanged freeze."""
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11) or np.__version__ != "2.3.5":
        raise RuntimeError("Use the registered Windows Python/NumPy environment")
    document = DESIGN.read_bytes()
    files = fingerprints(document)
    if "lab/exp003_batch.py" not in files:
        raise ValueError("Design is not frozen")
    for name, expected in files.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed source {name}")
    for name in (*files, "docs/experiments/003.md"):
        stored = subprocess.run(["git", "show", f"HEAD:{name}"], cwd=ROOT,
                                capture_output=True, check=True).stdout
        if stored != (ROOT / name).read_bytes():
            raise ValueError(f"Uncommitted {name}")
    raw = PANEL.read_bytes()
    if raw != encode():
        raise ValueError("Changed panel")
    return cases(json.loads(raw)["pairs"]), sha256(document).hexdigest()


def cases(pairs):
    return [dict(pair, key=f"{pair['pair']}-{level}", level=level, cutoff=cutoff)
            for pair in pairs for level, cutoff in CUTOFFS.items()]


@contextmanager
def exclusive(folder):
    """SQLite file lock. The system releases it even when the process is killed."""
    with closing(sqlite3.connect(folder / "lock.db", timeout=0, isolation_level=None)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            raise RuntimeError("Another batch holds this folder") from error
        yield


def initialize(db, design):
    """Call only while holding the lock, so a running row must belong to a dead process."""
    db.executescript("""
    CREATE TABLE IF NOT EXISTS attempts(
        id INTEGER PRIMARY KEY, phase TEXT NOT NULL, key TEXT NOT NULL, status TEXT NOT NULL,
        detail TEXT, cpu REAL, elapsed REAL, peak INTEGER, design TEXT NOT NULL);
    CREATE UNIQUE INDEX IF NOT EXISTS once_per_case ON attempts(phase,key) WHERE status='done';
    CREATE TABLE IF NOT EXISTS observations(
        key TEXT PRIMARY KEY, record TEXT NOT NULL, stream BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS checks(key TEXT PRIMARY KEY, report TEXT NOT NULL);
    """)
    if db.execute("SELECT 1 FROM attempts WHERE design<>?", (design,)).fetchone():
        raise ValueError("Ledger belongs to another design")
    with db:
        db.execute("""UPDATE attempts SET status='lost',detail='process ended',cpu=?,elapsed=?
                      WHERE status='running'""", (CASE_CPU, CASE_WALL))
    failed = db.execute("SELECT key,detail FROM attempts WHERE status='failed'").fetchone()
    if failed:
        raise RuntimeError(f"Quarantined after {failed[0]}: {failed[1]}")


def read_observation(db, row):
    record, stream = db.execute("SELECT record,stream FROM observations WHERE key=?",
                                (row["key"],)).fetchone()
    record = json.loads(record)
    if (len(stream) != 32 * (END + 1) or sha256(stream).hexdigest() != record["stream_sha256"]
            or record["actual_steps"] != END
            or record["world"] != DensityWorld(row["rule"], row["seed"], row["cutoff"]).world_id):
        raise ValueError("Damaged observation")
    return record, stream


def check_cells(row, stream, guard):
    """Literal per-cell reference for the preselected cases."""
    raw = pilot_initial(row["seed"], row["cutoff"]).tobytes()
    for tick in range(CELL_STEPS + 1):
        guard()
        if tick:
            raw = scalar_step(raw, row["rule"])
        if sha256(raw).digest() != stream[32 * tick:32 * (tick + 1)]:
            raise ValueError(f"Cell mismatch at {tick}")
    return CELL_STEPS


def pressure(folder):
    """Name the first shared resource the batch must yield, if any."""
    if psutil.cpu_percent() > 80:
        return "CPU"
    if psutil.virtual_memory().available < 2 * GiB:
        return "memory"
    if shutil.disk_usage(folder).free < 30 * GiB:
        return "disk"


def peak_memory():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def lower_priority():
    if sys.platform == "win32":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:
        os.nice(5)


def outcomes(db, rows):
    """Input for exp003.contrast. Unobserved or unverified cases stay None, never False."""
    result = {}
    for row in rows:
        checked = db.execute("SELECT 1 FROM attempts WHERE phase='verify' AND status='done' AND key=?",
                             (row["key"],)).fetchone()
        result[row["pair"], row["level"]] = (read_observation(db, row)[0]["repeated"]
                                             if checked else None)
    return result


def run(folder, phase, *, patience=60, poll=5):
    """Process every unfinished case once. Raises Stopped when it must yield."""
    if phase not in ("observe", "verify"):
        raise ValueError("Invalid phase")
    marks = [process_time(), monotonic()]
    folder = Path(folder)
    lower_priority()
    rows, design = preflight()
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive(folder), closing(sqlite3.connect(folder / "ledger.db")) as db:
        initialize(db, design)

        def spent():
            return process_time() - marks[0], monotonic() - marks[1]

        def finish(ident, status, detail):
            db.execute("UPDATE attempts SET status=?,detail=?,cpu=?,elapsed=?,peak=? WHERE id=?",
                       (status, detail, *spent(), peak_memory(), ident))

        def begin(kind, key):
            with db:
                return db.execute("INSERT INTO attempts(phase,key,status,design) VALUES(?,?,?,?)",
                                  (kind, key, "running", design)).lastrowid

        ident = begin("setup", "")
        with db:
            finish(ident, "overhead", phase)
        done = {key for key, in db.execute(
            "SELECT key FROM attempts WHERE phase=? AND status='done'", (phase,))}
        psutil.cpu_percent()
        sampled = monotonic()

        for row in rows:
            key = row["key"]
            if key in done:
                continue
            # Waiting costs no compute and is outside the elapsed budget.
            waited = 0
            while True:
                if (folder / "pause").exists():
                    raise Stopped("Paused")
                if waited == 0 and monotonic() - sampled < poll:
                    break
                reason = pressure(folder)
                sampled = monotonic()
                if reason is None:
                    break
                if waited >= patience:
                    raise Stopped(f"Yielded to {reason}")
                sleep(poll)
                waited += poll
            cpu, wall = db.execute(
                "SELECT total(cpu),total(elapsed) FROM attempts").fetchone()
            used = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
            if used > STORAGE - MiB:
                raise Stopped("Storage budget reached")
            if cpu >= CPU_BUDGET or wall >= WALL_BUDGET:
                raise Stopped("Time budget reached")

            def guard():
                case_cpu, case_wall = spent()
                if (folder / "pause").exists():
                    raise Stopped("Paused")
                if cpu + case_cpu >= CPU_BUDGET or wall + case_wall >= WALL_BUDGET:
                    raise Stopped("Time budget reached")
                if case_cpu >= CASE_CPU or case_wall >= CASE_WALL:
                    raise Stopped("Case limit reached")
                if peak_memory() >= MEMORY:
                    raise Stopped("Memory budget reached")

            marks[:] = process_time(), monotonic()
            ident = begin(phase, key)
            try:
                with db:  # Result and its done mark commit together or not at all.
                    if phase == "observe":
                        world = DensityWorld(row["rule"], row["seed"], row["cutoff"])
                        record, stream = measure(world, guard, end=END)
                        db.execute("INSERT INTO observations VALUES(?,?,?)",
                                   (key, json.dumps(record), stream))
                        read_observation(db, row)
                    else:
                        if not db.execute("SELECT 1 FROM observations WHERE key=?", (key,)).fetchone():
                            raise Stopped("Observe this case first")
                        record, stream = read_observation(db, row)
                        world = DensityWorld(row["rule"], row["seed"], row["cutoff"])
                        report = dict(frames=verify(world, record, stream, guard),
                                      cells=check_cells(row, stream, guard) if row["scalar_check"] else 0)
                        db.execute("INSERT INTO checks VALUES(?,?)", (key, json.dumps(report)))
                    guard()
                    finish(ident, "done", None)
            except BaseException as error:
                with db:
                    finish(ident, "failed" if isinstance(error, ValueError) else "stopped",
                           f"{type(error).__name__}: {error}")
                raise


def status(folder):
    path = Path(folder) / "ledger.db"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for line in db.execute("""SELECT phase,status,count(*),round(total(cpu),2),
                                  round(total(elapsed),2),max(peak) FROM attempts GROUP BY 1,2"""):
            print(*line)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("observe", "verify", "status"):
        raise SystemExit(__doc__)
    if sys.argv[2] == "status":
        status(sys.argv[1])
    else:
        try:
            run(sys.argv[1], sys.argv[2])
        except Stopped as reason:
            raise SystemExit(f"{reason}. Run again to resume.")
