"""Plan storage before writing. Never evict a previously committed file."""
from dataclasses import dataclass
import shutil

from .engine import replay

GIB = 1024**3
RESERVE = 30 * GIB
LIMIT = 20 * GIB
# Space for SQLite pages, rollback journal and a failure record.
METADATA = 1024**2


class CapacityError(RuntimeError):
    pass


@dataclass(frozen=True)
class Decision:
    tier: str
    reason: str
    budget: int
    source: str
    decision: str
    verified: bool


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS retention(
        job TEXT NOT NULL, tick INTEGER NOT NULL, attempt INTEGER NOT NULL,
        digest TEXT NOT NULL, tier TEXT NOT NULL, reason TEXT NOT NULL,
        budget INTEGER NOT NULL, source TEXT NOT NULL, decision TEXT NOT NULL,
        verified INTEGER NOT NULL, cpu_ns INTEGER NOT NULL, stop TEXT NOT NULL,
        active INTEGER, fragment BLOB, PRIMARY KEY(job,tick))""")


def available(root):
    used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return min(LIMIT - used, shutil.disk_usage(root).free - RESERVE)


def decide(db, root, job, spec, tick, raw):
    budget = available(root)
    if budget < METADATA:
        raise CapacityError("Insufficient capacity for minimum evidence")
    row = None
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='view' AND name='dispositions'").fetchone():
        row = db.execute("SELECT source,action FROM dispositions WHERE id=?", (job,)).fetchone()
    source, action = tuple(row) if row else ("unknown", "unknown")
    # Leave space for both temporary and final file plus a fragment and index.
    if budget >= METADATA + 8192 + 2 * len(raw):
        return Decision("D", "full-state", budget, source, action, False)
    if source.strip().casefold() in ("", "unknown", "未知") or action not in ("select", "audit"):
        raise CapacityError("Keep unclassified evidence at full fidelity")
    # A lower tier is permissible only after exact regeneration from the frozen law.
    for state in replay(spec.to_world(), tick):
        pass
    if state.tobytes() != raw:
        raise ValueError("Reconstruction mismatch")
    tier = "C" if budget >= METADATA + 8192 else "B"
    return Decision(tier, "capacity-replayed", budget, source, action, True)


def record(db, run, digest, decision, cpu_ns, stop, raw):
    detailed = decision.tier != "B"
    db.execute("INSERT INTO retention VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (run.job, run.tick, run.attempt, digest, decision.tier, decision.reason,
                decision.budget, decision.source, decision.decision, decision.verified,
                cpu_ns, stop, sum(raw) if detailed else None, raw[:128] if detailed else None))
