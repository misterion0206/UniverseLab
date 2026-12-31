"""Durable observation plans and monotonic progress, separate from the v1 worker."""
from dataclasses import asdict, dataclass
import json

from . import worlds
from .world_spec import WorldSpec


@dataclass(frozen=True)
class ObservationPlan:
    end: int
    stride: int = 1
    analysis: str = "v1"
    phase: str = "exploratory"
    comparison: str | None = None

    def __post_init__(self):
        if type(self.end) is not int or not 0 <= self.end < 2**63:
            raise ValueError("Invalid end")
        if type(self.stride) is not int or self.stride < 1:
            raise ValueError("Invalid stride")
        if self.phase not in ("legacy", "exploratory", "registered", "posthoc"):
            raise ValueError("Unknown observation phase")
        if not isinstance(self.analysis, str) or not self.analysis.strip():
            raise ValueError("Missing analysis version")
        if self.comparison is not None and not isinstance(self.comparison, str):
            raise ValueError("Expected comparison identifier")


@dataclass(frozen=True)
class RunRecord:
    job: str
    attempt: int
    tick: int


def initialize(db):
    if db.in_transaction:
        raise ValueError("Initialize outside a transaction")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS observations(
        job TEXT PRIMARY KEY NOT NULL, world TEXT NOT NULL, spec BLOB NOT NULL,
        plan TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS progress(
        sequence INTEGER PRIMARY KEY, job TEXT NOT NULL REFERENCES observations(job),
        attempt INTEGER NOT NULL, tick INTEGER NOT NULL, UNIQUE(job,attempt,tick));
    """)
    for table in ("observations", "progress"):
        for op in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS fixed_{table}_{op}
                BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'Immutable history'); END""")


def latest(db, job):
    row = db.execute("""SELECT job,attempt,tick FROM progress
                        WHERE job=? ORDER BY sequence DESC LIMIT 1""", (job,)).fetchone()
    if row is None:
        raise KeyError(job)
    return RunRecord(*row)


def read_plan(db, job):
    row = db.execute("SELECT spec,plan,world FROM observations WHERE job=?", (job,)).fetchone()
    if row is None:
        raise KeyError(job)
    spec = worlds.load(row[0])
    if spec.world_id != row[2]:
        raise ValueError("Stored identity does not match its specification")
    return spec, ObservationPlan(**json.loads(row[1]))


def _record(db, job, attempt, tick):
    db.execute("INSERT INTO progress(job,attempt,tick) VALUES(?,?,?)", (job, attempt, tick))
    return RunRecord(job, attempt, tick)


def _start(db, job, spec, plan, tick):
    if not isinstance(job, str) or not job.strip():
        raise ValueError("Expected a job identifier")
    if type(tick) is not int or not 0 <= tick <= plan.end:
        raise ValueError("Invalid initial progress")
    if db.in_transaction:
        raise ValueError("Use a dedicated connection")
    with db:
        db.execute("BEGIN IMMEDIATE")
        return _insert(db, job, spec, plan, tick)


def _insert(db, job, spec, plan, tick):
    """Caller holds the write transaction for the whole schedule."""
    db.execute("INSERT INTO observations VALUES(?,?,?,?)",
               (job, spec.world_id, spec.to_bytes(), json.dumps(asdict(plan), sort_keys=True)))
    return _record(db, job, 1, tick)


def start(db, job, spec, plan):
    if plan.phase == "legacy":
        raise ValueError("Use import_legacy for historical records")
    return _start(db, job, spec, plan, 0)


def import_legacy(db, row):
    spec = WorldSpec.from_legacy(row["rule"], row["seed"], engine_version=row["engine"])
    return _start(db, f"v1:{row['id']}", spec, ObservationPlan(256, phase="legacy"), row["tick"])


def advance(db, previous, *, tick=None):
    """No tick starts a new attempt at the last committed step."""
    if db.in_transaction:
        raise ValueError("Use a dedicated connection")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if latest(db, previous.job) != previous:
            raise ValueError("Stale run")
        _, plan = read_plan(db, previous.job)
        if previous.tick == plan.end:
            raise ValueError("Already complete")
        if tick is None:
            return _record(db, previous.job, previous.attempt + 1, previous.tick)
        if type(tick) is not int or not previous.tick < tick <= plan.end:
            raise ValueError("Invalid committed step")
        return _record(db, previous.job, previous.attempt, tick)
