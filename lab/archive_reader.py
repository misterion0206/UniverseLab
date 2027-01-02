"""Read-only, keyset-paged observation history. No frame cache or worker calls."""
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3

from .checkpoints import nearest
from .plans import latest, read_plan
from .worlds import law

SPAN = 32


def initialize(db):
    if db.in_transaction:
        raise ValueError("Initialize outside a transaction")
    # Index only known fields. Do not reconstruct a missing engine with defaults.
    db.executescript("""
    CREATE INDEX IF NOT EXISTS by_world ON observations(world,job);
    CREATE INDEX IF NOT EXISTS by_version ON observations(json_extract(CAST(spec AS TEXT),'$.engine'),job);
    CREATE INDEX IF NOT EXISTS by_seed ON observations(json_extract(CAST(spec AS TEXT),'$.seed'),job);
    CREATE INDEX IF NOT EXISTS by_experiment ON candidates(experiment,id);
    CREATE INDEX IF NOT EXISTS by_progress ON progress(job,sequence);
    """)


@contextmanager
def open_history(root):
    uri = (Path(root).resolve() / "runs.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA cache_size=-512")
        db.execute("BEGIN")
        yield db


def page(db, *, after="", limit=30, world=None, experiment=None, engine=None, seed=None):
    if type(limit) is not int or not 1 <= limit <= 30:
        raise ValueError("Expected 1 through 30 jobs")
    filters = ["o.job > ?"]
    values = [after]
    for column, value in (("o.world", world), ("c.experiment", experiment),
                          ("json_extract(CAST(o.spec AS TEXT),'$.engine')", engine),
                          ("json_extract(CAST(o.spec AS TEXT),'$.seed')", seed)):
        if value is not None:
            filters.append(column + "=?")
            values.append(value)
    # An archive without proposals has no experiment names. Do not create the table.
    chosen = db.execute("SELECT 1 FROM sqlite_master WHERE name='candidates'").fetchone()
    if not chosen and experiment is not None:
        return []
    name, join = ("c.experiment", "LEFT JOIN candidates c ON o.job=c.id") if chosen else ("NULL", "")
    query = f"""SELECT o.job,o.world,{name} AS experiment,
               json_extract(CAST(o.spec AS TEXT),'$.engine') AS engine,
               json_extract(CAST(o.spec AS TEXT),'$.seed') AS seed,
               (SELECT tick FROM progress p WHERE p.job=o.job ORDER BY sequence DESC LIMIT 1) AS tick
               FROM observations o {join} WHERE """
    return [dict(row) for row in db.execute(query + " AND ".join(filters) +
                                            " ORDER BY o.job LIMIT ?", (*values, limit))]


def interval(start, stop):
    if type(start) is not int or type(stop) is not int or start < 0 or not 1 <= stop-start <= SPAN:
        raise ValueError("Invalid frame interval")


def locate(db, job, start, stop):
    """Everything needed to recompute [start, stop), so the database can be closed first."""
    interval(start, stop)
    if stop > latest(db, job).tick + 1:
        raise ValueError("Beyond committed progress")
    try:
        spec, _ = read_plan(db, job)
        world = law(spec)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Cannot replay {job}: {exc}") from exc
    return world, *nearest(db, job, world, start)


def cut(world, base, state, start, stop):
    """Raw frames of [start, stop) from any earlier state. Touches no database."""
    for _ in range(base, start):
        state = world.step(state)
    out = [world.encode(state)]
    for _ in range(start + 1, stop):
        state = world.step(state)
        out.append(world.encode(state))
    return tuple(out)


def frames(db, job, start, stop):
    """Return at most 32 raw frames in [start, stop), through committed progress."""
    return cut(*locate(db, job, start, stop), start, stop)
