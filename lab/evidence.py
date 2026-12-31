"""Append-only observations and interpretations in an isolated research database."""
import json


def initialize(db):
    if db.in_transaction:
        raise ValueError("Initialize outside a transaction")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS events(
        id INTEGER PRIMARY KEY, world TEXT NOT NULL, kind TEXT NOT NULL,
        version TEXT NOT NULL, payload TEXT NOT NULL,
        replaces INTEGER UNIQUE REFERENCES events(id));
    CREATE TABLE IF NOT EXISTS citations(
        event INTEGER REFERENCES events(id), evidence INTEGER REFERENCES events(id),
        PRIMARY KEY(event,evidence));
    CREATE VIEW IF NOT EXISTS active_claims AS
        SELECT * FROM events e WHERE kind IN ('claim','correction')
        AND NOT EXISTS (SELECT 1 FROM events later WHERE later.replaces=e.id);
    """)
    for table in ("events", "citations"):
        for op in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS freeze_{table}_{op}
                BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'Historical record'); END""")


def append(db, world, kind, version, payload, *, citations=(), replaces=None):
    """Use one transaction per event. Corrections state the full replacement claim."""
    if db.in_transaction:
        raise ValueError("Expected a dedicated connection")
    if not all(isinstance(v, str) and v.strip() for v in (world, version)):
        raise ValueError("Missing world or method version")
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Missing record")
    refs = tuple(citations)
    required = {
        "observation": ("run", "state_ref"),
        "analysis": ("metric", "value"),
        "claim": ("text", "alternative", "scope"),
        "correction": ("text", "alternative", "scope", "reason"),
        "withdrawal": ("reason",),
    }
    if kind not in required or any(key not in payload for key in required[kind]):
        raise ValueError("Incomplete event")
    if (kind in ("correction", "withdrawal")) != (replaces is not None):
        raise ValueError("Invalid replacement target")
    if bool(refs) != (kind in ("analysis", "claim", "correction")):
        raise ValueError("Unexpected or missing citations")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    with db:
        db.execute("BEGIN IMMEDIATE")
        if replaces is not None and not db.execute(
            "SELECT 1 FROM active_claims WHERE id=? AND world=?", (replaces, world)
        ).fetchone():
            raise ValueError("Target must be an active claim of this world")
        for ref in refs:
            row = db.execute("SELECT kind FROM events WHERE id=? AND world=?", (ref, world)).fetchone()
            allowed = ("observation",) if kind == "analysis" else ("observation", "analysis")
            if not row or row[0] not in allowed:
                raise ValueError("Invalid evidence")
        key = db.execute("""INSERT INTO events(world,kind,version,payload,replaces)
                            VALUES(?,?,?,?,?)""", (world, kind, version, data, replaces)).lastrowid
        db.executemany("INSERT INTO citations VALUES(?,?)", [(key, ref) for ref in refs])
        return key
