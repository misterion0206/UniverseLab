"""Exact first recurrence in a bounded v1 grid trajectory."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .engine import replay


@dataclass(frozen=True)
class Cycle:
    first_repeat: int
    entry: int
    period: int


@dataclass(frozen=True)
class Scan:
    cycle: Cycle | None
    compared: int
    index_bytes: int


def scan(spec, end, *, digest=sha256, index_limit=64 * 1024**2):
    """Keep only a digest/step index on disk. Replay hits to reject collisions."""
    if type(end) is not int or not 0 <= end < 2**63:
        raise ValueError("Invalid observation end")
    if type(index_limit) is not int or index_limit < 16384:
        raise ValueError("Insufficient index capacity")
    world = spec.to_world()
    with TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp) / "hits.db")) as db:
        db.execute("PRAGMA journal_mode=OFF")  # Disposable, never reopened for recovery.
        db.execute("PRAGMA cache_size=-256")
        page = db.execute("PRAGMA page_size").fetchone()[0]
        db.execute(f"PRAGMA max_page_count={index_limit // page}")
        db.execute("CREATE TABLE hits(hash BLOB, tick INTEGER, PRIMARY KEY(hash,tick)) WITHOUT ROWID")
        compared = 0
        found = None
        for tick, frame in enumerate(replay(world, end)):
            raw = frame.tobytes()
            key = digest(raw).digest()
            for (prior,) in db.execute("SELECT tick FROM hits WHERE hash=? ORDER BY tick", (key,)):
                compared += 1
                candidate = next(islice(replay(world, prior), prior, None))
                if candidate.tobytes() == raw:
                    found = Cycle(tick, prior, tick - prior)
                    break
            if found:
                break
            db.execute("INSERT INTO hits VALUES(?,?)", (key, tick))
        size = db.execute("PRAGMA page_count").fetchone()[0] * page
        return Scan(found, compared, size)
