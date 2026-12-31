"""One fenced writer per M1d runs.db, regardless of the server port."""
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3
import time
import uuid

from . import plans


class LostLease(RuntimeError):
    pass


@dataclass(frozen=True)
class Lease:
    owner: str
    generation: int


def initialize(db):
    path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    if path.name != "runs.db":
        raise ValueError("Use the directory's canonical runs.db")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS writer(
        id INTEGER PRIMARY KEY CHECK(id=1), owner TEXT, generation INTEGER, expires REAL);
    INSERT OR IGNORE INTO writer VALUES(1,NULL,0,0);
    CREATE TABLE IF NOT EXISTS failures(
        job TEXT NOT NULL, attempt INTEGER NOT NULL, tick INTEGER NOT NULL,
        error TEXT NOT NULL, retry_at REAL, PRIMARY KEY(job,attempt));
    """)


def _ttl(seconds):
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected positive lease duration")
    return seconds


@contextmanager
def hold(db, *, seconds=60):
    if db.in_transaction:
        raise ValueError("Use a dedicated connection")
    owner = uuid.uuid4().hex
    with db:
        db.execute("BEGIN IMMEDIATE")
        now = time.time()
        result = db.execute("""UPDATE writer SET owner=?,generation=generation+1,expires=?
            WHERE id=1 AND expires<=?""", (owner, now + _ttl(seconds), now))
        if not result.rowcount:
            raise LostLease("Directory already leased")
        lease = Lease(owner, db.execute("SELECT generation FROM writer").fetchone()[0])
    try:
        yield lease
    finally:
        if db.in_transaction:
            db.rollback()
        with db:
            db.execute("""UPDATE writer SET expires=0,owner=NULL
                WHERE owner=? AND generation=?""", (owner, lease.generation))


def check(db, lease):
    if not db.execute("""SELECT 1 FROM writer WHERE owner=? AND generation=? AND expires>?""",
                      (lease.owner, lease.generation, time.time())).fetchone():
        raise LostLease("Expired or superseded writer")


def renew(db, lease, *, seconds=60):
    if db.in_transaction:
        raise ValueError("Renew outside a transaction")
    with db:
        db.execute("BEGIN IMMEDIATE")
        check(db, lease)
        db.execute("UPDATE writer SET expires=? WHERE id=1", (time.time() + _ttl(seconds),))


def dispatch(db, lease):
    """One bounded pass. Skip pending backoff and terminal failures on restart."""
    from .checkpoints import commit_chunk

    check(db, lease)
    jobs = db.execute("""SELECT o.job FROM observations o LEFT JOIN failures f
        ON f.job=o.job AND f.attempt=(SELECT max(attempt) FROM failures WHERE job=o.job)
        WHERE f.job IS NULL OR f.retry_at<=? ORDER BY o.rowid""", (time.time(),)).fetchall()
    for (job,) in jobs:
        run = plans.latest(db, job)
        try:
            _, plan = plans.read_plan(db, job)
            if run.tick != plan.end:
                commit_chunk(db, run, lease=lease)
        except (ValueError, OSError, sqlite3.OperationalError) as exc:
            with db:
                db.execute("BEGIN IMMEDIATE")
                check(db, lease)
                if plans.latest(db, job) != run:
                    raise ValueError("Concurrent progress") from exc
                count = db.execute("SELECT count(*) FROM failures WHERE job=? AND tick=?",
                                   (job, run.tick)).fetchone()[0]
                transient = isinstance(exc, (OSError, sqlite3.OperationalError))
                retry = time.time() + 2**count if transient and count < 3 else None
                db.execute("INSERT INTO failures VALUES(?,?,?,?,?)",
                           (job, run.attempt, run.tick, type(exc).__name__, retry))
                if retry is not None:
                    plans._record(db, job, run.attempt + 1, run.tick)
                check(db, lease)
