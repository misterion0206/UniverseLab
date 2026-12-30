"""Synthetic v1 data for migration tests only. The test owns the sole writer."""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import platform
import shutil
import sqlite3

import numpy as np

from lab.engine import World, replay
from lab.research import observe, research_card

DB = "lab.sqlite3"
# Freeze the old schema independently of any future changes in store.connect.
SCHEMA = """
CREATE TABLE jobs(
    id INTEGER PRIMARY KEY, rule TEXT, seed INTEGER, engine TEXT, source TEXT,
    state TEXT DEFAULT 'queued', tick INTEGER DEFAULT 0, digest TEXT,
    tier TEXT, report TEXT, created INTEGER, elapsed REAL DEFAULT 0);
CREATE TRIGGER immutable BEFORE UPDATE OF rule,seed,engine ON jobs
    BEGIN SELECT RAISE(ABORT,'Immutable world'); END;
"""

# id, rule, seed, committed tick, tier, v1 fingerprint
COMMITTED = (
    (1, "B3/S23", 1, 64, None, "9701f0fd26a084bbdfabdddeed5ce703029585db8d9e10e308dd9ed22f85839e"),
    (2, "B3/S23", 2, 32, None, "132609fa082cd52cbae7d7bad281bb82bce82461384e86485d0d495d3a188c7a"),
    (3, "B8/S", 3, 256, "B", "055a668398d735b23c0a222423a3a82e72c7fc244bcf194b97482ae6da57ec72"),
    (4, "B258/S01234567", 33, 256, "C", "e89622523f64e7afba3cdde8965f47b111d29f7d0d99f3bfa957f1078b50928d"),
    (5, "B3/S23", 5, 256, "D", "48c65a74bdec83da8597a3cb1d2e3b68027408827eb9432c37304a333f0a601a"),
)


def populate(db, root):
    for key, rule, seed, tick, tier, digest in COMMITTED:
        frames = list(replay(World(rule, seed), tick))
        report = None
        if tier:
            stats = observe(frames)
            report = json.dumps({**stats, "card": research_card(stats)}, ensure_ascii=False)
        db.execute("""INSERT INTO jobs VALUES(?,?,?,'1','fixture',?,?,?,?,?,100,0.5)""",
                   (key, rule, seed, "done" if tier else "running", tick, digest, tier, report))
        if key != 2 and tier not in ("B", "C"):
            (root / f"{key}-{tick}.bin").write_bytes(frames[-1].tobytes())
    db.execute("""INSERT INTO jobs(id,rule,seed,engine,source,created)
                  VALUES(6,'B3/S23',6,'1','fixture',100)""")
    db.execute("""INSERT INTO jobs VALUES(7,'B3/S23',7,'unknown','fixture','running',
                  32,'opaque-digest',NULL,NULL,100,0.5)""")
    (root / "7-32.bin").write_bytes(b"opaque checkpoint")
    (root / "1-96.bin").write_bytes(b"renamed before commit")
    (root / "2-64.tmp").write_bytes(b"partial")


def hashes(root):
    # SQLite's transient shared memory holds reader locks, not committed data.
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in root.iterdir()
            if p.name != DB + "-shm"}


@contextmanager
def legacy_source(root, *, empty=False):
    root.mkdir()
    with closing(sqlite3.connect(root / DB)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        if not empty:
            with db:
                populate(db, root)
            assert (root / (DB + "-wal")).stat().st_size > 0
        # Leave committed rows in WAL. No writer runs during backup or restore.
        db.execute("PRAGMA query_only=ON")
        before = hashes(root)
        try:
            yield root
        finally:
            assert hashes(root) == before


def readonly(root):
    return closing(sqlite3.connect((root / DB).as_uri() + "?mode=ro", uri=True))


def inventory(db, root):
    db.row_factory = sqlite3.Row
    for row in db.execute("SELECT * FROM jobs ORDER BY id"):
        key, tick, engine = row["id"], row["tick"], row["engine"]
        name = f"{key}-{tick}.bin"
        present = (root / name).is_file()
        if engine != "1":
            status = "unsupported"
        elif not tick:
            status = "not-started"
        elif present:
            status = "retained"
        elif row["state"] == "done" and row["tier"] in ("B", "C"):
            status = "not-retained"
        else:
            status = "missing"
        yield dict(id=key, tick=tick, engine=engine, status=status,
                   file=name if present and tick else None)


def backup(root, archive):
    archive.mkdir()
    with readonly(root) as source, closing(sqlite3.connect(archive / DB)) as copy:
        source.backup(copy)
        jobs = list(inventory(copy, root))
        for job in jobs:
            if job["file"]:
                shutil.copyfile(root / job["file"], archive / job["file"])
    manifest = dict(jobs=jobs, files=hashes(archive), python=platform.python_version(),
                    sqlite=sqlite3.sqlite_version, numpy=np.__version__)
    (archive / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def restore_backup(archive, target):
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    files = {DB, *(job["file"] for job in manifest["jobs"] if job["file"])}
    actual = hashes(archive)
    del actual["manifest.json"]
    if actual != manifest["files"] or set(actual) != files:
        raise ValueError("Legacy backup contents changed")
    target.mkdir()
    for name in files:
        shutil.copyfile(archive / name, target / name)
    if hashes(target) != actual:
        raise ValueError("Restored bytes differ from backup")
    return manifest["jobs"]
