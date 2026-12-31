"""Persist pre-decision data and a mutually exclusive action per selection point."""
import json


def initialize(db):
    if db.in_transaction:
        raise ValueError("Initialize outside a transaction")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS candidates(
        id TEXT PRIMARY KEY NOT NULL, experiment TEXT NOT NULL, hypothesis TEXT NOT NULL,
        source TEXT NOT NULL, proposal TEXT NOT NULL, cost_cpu_ms INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS choices(
        sequence INTEGER PRIMARY KEY, candidate TEXT NOT NULL REFERENCES candidates(id),
        point TEXT NOT NULL, policy TEXT NOT NULL, visible_tick INTEGER NOT NULL,
        features TEXT NOT NULL, probability REAL, action TEXT NOT NULL, reason TEXT NOT NULL,
        created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(candidate,point));
    CREATE TABLE IF NOT EXISTS outcomes(
        candidate TEXT PRIMARY KEY NOT NULL REFERENCES candidates(id), observation TEXT NOT NULL);
    CREATE VIEW IF NOT EXISTS dispositions AS
        SELECT c.*, d.point,d.policy,d.visible_tick,d.features,d.probability,d.action,d.reason,
               o.observation
        FROM candidates c LEFT JOIN choices d ON d.sequence=(
            SELECT max(sequence) FROM choices WHERE candidate=c.id)
        LEFT JOIN outcomes o ON c.id=o.candidate;
    """)
    for table in ("candidates", "choices", "outcomes"):
        for op in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS keep_{table}_{op}
                BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'Historical record'); END""")


def _text(*fields):
    if not all(type(v) is str and v.strip() for v in fields):
        raise ValueError("Missing identifier or reason")


def _encode(data):
    if type(data) is not dict or not all(type(k) is str for k in data):
        raise ValueError("Expected a data object")
    return json.dumps(data, allow_nan=False, sort_keys=True)


def propose(db, key, *, experiment, hypothesis, source, proposal, cost_cpu_ms):
    _text(key, experiment, hypothesis, source)
    if type(cost_cpu_ms) is not int or cost_cpu_ms < 0:
        raise ValueError("Invalid proposal cost")
    values = (key, experiment, hypothesis, source, _encode(proposal), cost_cpu_ms)
    db.execute("INSERT INTO candidates VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING", values)
    if tuple(db.execute("SELECT * FROM candidates WHERE id=?", (key,)).fetchone()) != values:
        raise ValueError("Conflicting candidate")


def choose(db, key, point, *, policy, visible_tick, features, probability, action, reason):
    _text(key, point, policy, reason)
    if type(visible_tick) is not int or visible_tick < 0:
        raise ValueError("Invalid feature cutoff")
    if action not in ("select", "reject", "defer", "audit"):
        raise ValueError("Unknown action")
    if probability is not None and (type(probability) not in (int, float)
                                    or not 0 <= probability <= 1):
        raise ValueError("Invalid probability")
    if action == "audit" and not probability:
        raise ValueError("Audit needs a positive sampling probability")
    values = (key, point, policy, visible_tick, _encode(features), probability, action, reason)
    db.execute("""INSERT INTO choices(candidate,point,policy,visible_tick,features,
                  probability,action,reason) VALUES(?,?,?,?,?,?,?,?)
                  ON CONFLICT(candidate,point) DO NOTHING""", values)
    saved = db.execute("""SELECT candidate,point,policy,visible_tick,features,probability,
                          action,reason FROM choices WHERE candidate=? AND point=?""", (key, point))
    if tuple(saved.fetchone()) != values:
        raise ValueError("Conflicting decision")


def observed(db, key, observation):
    _text(key, observation)
    row = db.execute("SELECT action,observation FROM dispositions WHERE id=?", (key,)).fetchone()
    if row and row[1] == observation:
        return
    if not row or row[0] not in ("select", "audit") or row[1] is not None:
        raise ValueError("No open observation")
    db.execute("INSERT INTO outcomes VALUES(?,?)", (key, observation))
