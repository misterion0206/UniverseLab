"""L0 metadata only. Keep raw samples and blind answers out of this catalog."""
from hashlib import sha256

PURPOSES = ("exploration", "calibration", "replay", "corpus", "blind", "external-model")


def initialize(db):
    if db.in_transaction:
        raise ValueError("Initialize outside a transaction")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS samples(
        sample TEXT PRIMARY KEY NOT NULL, digest TEXT NOT NULL, purpose TEXT NOT NULL,
        source TEXT, version TEXT, rights TEXT, quarantine TEXT);
    CREATE INDEX IF NOT EXISTS by_digest ON samples(digest);
    CREATE VIEW IF NOT EXISTS discovery_candidates AS
        SELECT digest, min(sample) AS representative FROM samples
        GROUP BY digest
        HAVING sum(CASE WHEN purpose='exploration' AND quarantine IS NULL
                        THEN 0 ELSE 1 END)=0;
    CREATE TRIGGER IF NOT EXISTS retain_samples BEFORE DELETE ON samples
        BEGIN SELECT RAISE(ABORT,'Preserve sample history'); END;
    CREATE TRIGGER IF NOT EXISTS freeze_samples BEFORE UPDATE ON samples
        BEGIN SELECT RAISE(ABORT,'Preserve sample history'); END;
    """)


def register(db, sample, data, purpose, *, source=None, version=None, rights=None):
    """Register canonical sample bytes by digest. Caller owns the transaction."""
    if not isinstance(sample, str) or not sample.strip() or purpose not in PURPOSES:
        raise ValueError("Invalid sample identifier or purpose")
    if not isinstance(data, bytes) or not data:
        raise ValueError("Expected nonempty canonical bytes")
    missing = []
    for key, value in (("source", source), ("version", version), ("rights", rights)):
        if value is not None and not isinstance(value, str):
            raise TypeError(key)
        if value is None or value.strip().casefold() in ("", "unknown", "?", "n/a", "未知"):
            missing.append(key)
    record = (sample, sha256(data).hexdigest(), purpose, source, version, rights,
              ",".join(missing) or None)
    db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?,?) ON CONFLICT(sample) DO NOTHING", record)
    if db.execute("SELECT * FROM samples WHERE sample=?", (sample,)).fetchone()[:] != record:
        raise ValueError("Sample identifier already has a different origin")


def lookup(db, sample):
    result = db.execute("SELECT * FROM samples WHERE sample=?", (sample,))
    row = result.fetchone()
    if row is None:
        raise KeyError(sample)
    return dict(zip((col[0] for col in result.description), row))
