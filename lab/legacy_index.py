"""Build a separate index for one frozen legacy backup. Never run the worker."""
from contextlib import closing
from pathlib import Path
import sqlite3

from .world_spec import WorldSpec


def index_backup(root, destination):
    """Return mapped and pending counts. A changed input requires a fresh index."""
    source = (Path(root) / "lab.sqlite3").resolve(strict=True)
    target = Path(destination).resolve()
    if target.is_relative_to(source.parent) or (target.exists() and target.samefile(source)):
        raise ValueError("Keep the index outside the backup")
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as old, \
            closing(sqlite3.connect(target)) as db, db:
        old.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS worlds(id TEXT PRIMARY KEY, spec BLOB NOT NULL)")
        # No affinity on original fields: keep malformed inputs unchanged.
        db.execute("""CREATE TABLE IF NOT EXISTS legacy(
            job INTEGER PRIMARY KEY, rule, seed, engine, world TEXT REFERENCES worlds(id),
            reason TEXT, CHECK ((world IS NULL) != (reason IS NULL)))""")
        mapped = pending = 0
        for row in old.execute("SELECT id,rule,seed,engine FROM jobs ORDER BY id"):
            job, rule, seed, engine = row
            try:
                spec = WorldSpec.from_legacy(rule, seed, engine_version=engine)
            except ValueError as error:
                world, reason = None, str(error)
                pending += 1
            else:
                world, reason = spec.world_id, None
                payload = spec.to_bytes()
                db.execute("INSERT INTO worlds VALUES(?,?) ON CONFLICT(id) DO NOTHING",
                           (world, payload))
                if db.execute("SELECT spec FROM worlds WHERE id=?", (world,)).fetchone() != (payload,):
                    raise ValueError("Conflicting world specification")
                mapped += 1
            record = (job, rule, seed, engine, world, reason)
            db.execute("INSERT INTO legacy VALUES(?,?,?,?,?,?) ON CONFLICT(job) DO NOTHING", record)
            if db.execute("SELECT * FROM legacy WHERE job=?", (job,)).fetchone() != record:
                raise ValueError(f"Conflicting legacy job {job}")
        if db.execute("SELECT count(*) FROM legacy").fetchone()[0] != mapped + pending:
            raise ValueError("Legacy job set changed")
        return mapped, pending
