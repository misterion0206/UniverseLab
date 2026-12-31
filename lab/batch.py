"""Shared experiment ledger: freeze check, budget, yielding, resume and verification.

Generalised from the frozen lab/exp003_batch.py, which stays as it was. An experiment
supplies its cases and three pure functions. Nothing here can change a measurement.

python -m lab.expNNN FOLDER observe|verify|status [PATIENCE_SECONDS]
Create FOLDER/pause to stop. Run the same command again to resume.
Not charged: waiting, and a process killed during preflight, before the ledger is open.
"""
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
from time import monotonic, process_time, sleep

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
GiB, MiB = 1024**3, 1024**2
SETTLE = 0.5  # Seconds of load to sample before the first case.


@dataclass(frozen=True)
class Budget:
    cpu_s: float
    wall_s: float
    case_cpu_s: float   # Also charged for an attempt that vanished with its process.
    case_wall_s: float
    memory: int = 256 * MiB
    storage: int = 128 * MiB


@dataclass(frozen=True)
class Experiment:
    name: str
    design: str         # Repository path of the frozen document that lists every SHA-256.
    required: tuple     # Paths the document must list, at least the code of this experiment.
    cases: Callable     # () -> rows, each with a unique "key", in execution order.
    observe: Callable   # (row, guard) -> (record, stream of bytes)
    check: Callable     # (row, record, stream) raises ValueError on damaged evidence.
    verify: Callable    # (row, record, stream, guard) -> report. ValueError on disagreement.
    budget: Budget
    platform: tuple = ("win32", "3.11", "2.3.5")


class Stopped(RuntimeError):
    """Retryable stop. No observation is kept from this attempt."""


def fingerprints(document):
    return {name: digest for digest, name in
            re.findall(r"^([0-9a-f]{64})  (\S+)$", document.decode("utf-8"), re.M)}


def environment():
    return sys.platform, ".".join(platform.python_version_tuple()[:2]), np.__version__


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def design_digest(experiment):
    return sha256((ROOT / experiment.design).read_bytes()).hexdigest()


def preflight(experiment):
    """Return the cases and design digest, only from a committed and unchanged freeze."""
    if environment() != experiment.platform:
        raise RuntimeError(f"Use the registered environment {experiment.platform}")
    document = (ROOT / experiment.design).read_bytes()
    files = fingerprints(document)
    if not experiment.required or not set(experiment.required) <= set(files):
        raise ValueError("Design is not frozen")
    for name, expected in files.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed source {name}")
    for name in (*files, experiment.design):
        if git("show", f"HEAD:{name}") != (ROOT / name).read_bytes():
            raise ValueError(f"Uncommitted {name}")
    return experiment.cases(), sha256(document).hexdigest()


@contextmanager
def exclusive(folder):
    """SQLite file lock. The system releases it even when the process is killed."""
    with closing(sqlite3.connect(folder / "lock.db", timeout=0, isolation_level=None)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            raise RuntimeError("Another batch holds this folder") from error
        yield


def initialize(db, design, budget):
    """Call only while holding the lock, so a running row must belong to a dead process."""
    db.executescript("""
    CREATE TABLE IF NOT EXISTS attempts(
        id INTEGER PRIMARY KEY, phase TEXT NOT NULL, key TEXT NOT NULL, status TEXT NOT NULL,
        detail TEXT, cpu REAL, elapsed REAL, peak INTEGER, design TEXT NOT NULL);
    CREATE UNIQUE INDEX IF NOT EXISTS once_per_case ON attempts(phase,key) WHERE status='done';
    CREATE TABLE IF NOT EXISTS observations(
        key TEXT PRIMARY KEY, record TEXT NOT NULL, stream BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS checks(
        key TEXT PRIMARY KEY, evidence TEXT NOT NULL, report TEXT NOT NULL);
    """)
    if db.execute("SELECT 1 FROM attempts WHERE design<>?", (design,)).fetchone():
        raise ValueError("Ledger belongs to another design")
    with db:
        db.execute("""UPDATE attempts SET status='lost',detail='process ended',cpu=?,elapsed=?
                      WHERE status='running'""", (budget.case_cpu_s, budget.case_wall_s))
    failed = db.execute("SELECT key,detail FROM attempts WHERE status='failed'").fetchone()
    if failed:
        raise RuntimeError(f"Quarantined after {failed[0]}: {failed[1]}")


def read(db, experiment, row):
    """Return the record, stream and one digest over both. Any damage is a ValueError."""
    found = db.execute("SELECT record,stream FROM observations WHERE key=?",
                       (row["key"],)).fetchone()
    if found is None:
        raise ValueError(f"Missing observation {row['key']}")
    text, stream = found
    try:
        record = json.loads(text)
        if sha256(stream).hexdigest() != record["stream_sha256"]:
            raise ValueError("Damaged observation")
        experiment.check(row, record, stream)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Damaged observation") from error
    return record, stream, sha256(sha256(text.encode()).digest() + stream).hexdigest()


def sealed(evidence, report):
    """One digest over the verified evidence and the stored text of its report."""
    return sha256(f"{evidence}\n{report}".encode()).hexdigest()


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


def verified(db, experiment, rows):
    """Map key to its record. Unobserved or unverified cases stay None, never False."""
    if db.execute("SELECT 1 FROM attempts WHERE design<>?", (design_digest(experiment),)).fetchone():
        raise ValueError("Ledger belongs to another design")
    done = {key for key, in db.execute(
        "SELECT key FROM attempts WHERE phase='verify' AND status='done'")}
    checked, out = {k: v for k, *v in db.execute("SELECT key,evidence,report FROM checks")}, {}
    for row in rows:
        key = row["key"]
        out[key] = None
        if key in done:
            out[key], _, evidence = read(db, experiment, row)
            seal, report = checked.get(key, (None, ""))
            if seal != sealed(evidence, report):
                raise ValueError(f"Evidence of {key} is not what was verified")
    return out


def run(experiment, folder, phase, *, patience=60, poll=5):
    """Process every unfinished case once. Raises Stopped when it must yield."""
    if phase not in ("observe", "verify"):
        raise ValueError("Invalid phase")
    if not (math.isfinite(patience) and patience >= 0 and (poll > 0 or patience == 0)):
        raise ValueError("Waiting needs a finite patience and a positive poll")
    marks, budget = [process_time(), monotonic()], experiment.budget
    folder = Path(folder)
    lower_priority()
    rows, design = preflight(experiment)
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Duplicate case")
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive(folder), closing(sqlite3.connect(folder / "ledger.db")) as db:
        initialize(db, design, budget)

        def spent():
            return process_time() - marks[0], monotonic() - marks[1]

        def finish(ident, status, detail):
            # An interrupt can arrive after the commit. A settled attempt keeps its status.
            db.execute("""UPDATE attempts SET status=?,detail=?,cpu=?,elapsed=?,peak=?
                          WHERE id=? AND status='running'""",
                       (status, detail, *spent(), peak_memory(), ident))

        def begin(kind, key):
            with db:
                return db.execute("INSERT INTO attempts(phase,key,status,design) VALUES(?,?,?,?)",
                                  (kind, key, "running", design)).lastrowid

        def halt(reason):
            """Stop before a case begins. Kept in the ledger, at no cost of its own."""
            with db:
                db.execute("""INSERT INTO attempts(phase,key,status,detail,cpu,elapsed,design)
                              VALUES('setup','','stopped',?,0,0,?)""", (f"{phase}: {reason}", design))
            raise Stopped(reason)

        ident = begin("setup", "")
        with db:
            finish(ident, "overhead", phase)
        done = {key for key, in db.execute(
            "SELECT key FROM attempts WHERE phase=? AND status='done'", (phase,))}
        if phase == "verify":
            observed = {key for key, in db.execute(
                "SELECT key FROM attempts WHERE phase='observe' AND status='done'")}
            if not {row["key"] for row in rows} <= observed:
                halt("Observe every case first")
            stored = {key for key, in db.execute("SELECT key FROM observations")}
            for row in rows:
                if row["key"] not in stored:
                    raise ValueError(f"Missing observation {row['key']}")
        psutil.cpu_percent()
        sampled = None

        for row in rows:
            key = row["key"]
            if key in done:
                continue
            # Waiting costs no compute and is outside the elapsed budget.
            if sampled is None:
                sleep(SETTLE)
            waited = 0
            while True:
                if (folder / "pause").exists():
                    halt("Paused")
                if waited == 0 and sampled is not None and monotonic() - sampled < poll:
                    break
                reason = pressure(folder)
                sampled = monotonic()
                if reason is None:
                    break
                if waited >= patience:
                    halt(f"Yielded to {reason}")
                pause = min(poll, patience - waited)
                sleep(pause)
                waited += pause
            marks[:] = process_time(), monotonic()
            cpu, wall = db.execute("SELECT total(cpu),total(elapsed) FROM attempts").fetchone()
            used = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
            if used > budget.storage - MiB:
                halt("Storage budget reached")
            # Leave room for a whole case, because a lost one is charged at its limit.
            if cpu + budget.case_cpu_s > budget.cpu_s or wall + budget.case_wall_s > budget.wall_s:
                halt("Time budget reached")

            def guard():
                case_cpu, case_wall = spent()
                if (folder / "pause").exists():
                    raise Stopped("Paused")
                if cpu + case_cpu >= budget.cpu_s or wall + case_wall >= budget.wall_s:
                    raise Stopped("Time budget reached")
                if case_cpu >= budget.case_cpu_s or case_wall >= budget.case_wall_s:
                    raise Stopped("Case limit reached")
                if peak_memory() >= budget.memory:
                    raise Stopped("Memory budget reached")

            def fits(size):
                if used + size > budget.storage - MiB:
                    raise Stopped("Storage budget reached")

            ident = begin(phase, key)
            try:
                with db:  # Result and its done mark commit together or not at all.
                    if phase == "observe":
                        record, stream = experiment.observe(row, guard)
                        text = json.dumps(record, allow_nan=False)
                        fits(len(text) + len(stream))
                        db.execute("INSERT INTO observations VALUES(?,?,?)", (key, text, stream))
                        read(db, experiment, row)
                    else:
                        record, stream, evidence = read(db, experiment, row)
                        report = json.dumps(experiment.verify(row, record, stream, guard),
                                            allow_nan=False)
                        fits(len(report))
                        db.execute("INSERT INTO checks VALUES(?,?,?)",
                                   (key, sealed(evidence, report), report))
                    guard()
                    finish(ident, "done", None)
            except BaseException as error:
                # Only outside trouble may be retried. Everything else repeats, so quarantine it.
                outside = (isinstance(error, (Stopped, OSError, MemoryError,
                                              sqlite3.OperationalError))
                           or not isinstance(error, Exception))
                with db:
                    finish(ident, "stopped" if outside else "failed",
                           f"{type(error).__name__}: {error}")
                raise


def connect(folder):
    """Read-only view of a ledger."""
    path = Path(folder).resolve() / "ledger.db"
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True))


def summary(db):
    """Whole-ledger use, start-up included, and every stop or unfinished attempt."""
    names = ("phase", "status", "attempts", "cpu_s", "elapsed_s", "peak_bytes")
    use = db.execute("""SELECT phase,status,count(*),round(total(cpu),6),round(total(elapsed),6),
                        max(peak) FROM attempts GROUP BY 1,2 ORDER BY 1,2""").fetchall()
    unfinished = db.execute("""SELECT id,phase,key,status,detail FROM attempts
                               WHERE status NOT IN ('done','overhead') ORDER BY id""").fetchall()
    return dict(use=[dict(zip(names, line)) for line in use],
                unfinished=[dict(zip(("id", "phase", "key", "status", "detail"), line))
                            for line in unfinished])


def status(folder):
    with connect(folder) as db:
        return db.execute("""SELECT phase,status,count(*),round(total(cpu),2),
                             round(total(elapsed),2),max(peak) FROM attempts GROUP BY 1,2""").fetchall()


def costs(db, key, design):
    """Every attempt counts, including stopped and lost ones. Refuses an unsettled ledger."""
    line, elapsed, peaks, done = {}, 0, [], []
    for phase in ("observe", "verify"):
        events = db.execute("""SELECT status,cpu,elapsed,peak,design FROM attempts
                               WHERE phase=? AND key=? ORDER BY id""", (phase, key)).fetchall()
        if any(e[0] in ("running", "failed") or e[4] != design for e in events):
            raise ValueError(f"Unreconciled ledger: {key}")
        done.append(bool(events) and events[-1][0] == "done")
        line[phase + "_attempts"] = len(events)
        line[phase + "_cpu_s"] = round(sum(e[1] for e in events), 6)
        elapsed += sum(e[2] for e in events)
        peaks += [e[3] for e in events if e[3]]
    line.update(elapsed_s=round(elapsed, 6), peak_bytes=max(peaks, default=None),
                status="done" if all(done) else "missing")
    return line


def main(experiment, args):
    if len(args) not in (2, 3) or args[1] not in ("observe", "verify", "status"):
        raise SystemExit(__doc__)
    if args[1] == "status":
        for line in status(args[0]):
            print(*line)
        return
    try:
        run(experiment, args[0], args[1], patience=float(args[2]) if len(args) == 3 else 60)
    except Stopped as reason:
        raise SystemExit(f"{reason}. Run again to resume.")
