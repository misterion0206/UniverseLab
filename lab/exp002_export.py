"""Emit compact evidence tables from the local ledger. No frame files are published."""
import csv
import json
from pathlib import Path
import sqlite3
import sys

from .exp002_batch import FREEZE, preflight, read_observation


def export(db, phase, output):
    writer = csv.writer(output, lineterminator="\n")
    columns = ["case", "status", "attempts", "cpu_s", "elapsed_s", "peak_bytes"]
    if phase == "observe":
        columns += ["actual_steps", "inferred_steps", "verification_steps", "first_repeat",
                    "entry", "period", "repeated_short", "repeated_long", "stream_sha256"]
    elif phase == "verify":
        columns += ["frames", "scalar_transitions", "wrong_boundary_cells"]
    else:
        raise ValueError("Unknown phase")
    writer.writerow(columns)
    for row in preflight():
        key = row["case"]
        events = db.execute("""SELECT status,cpu,elapsed,peak,freeze FROM attempts
                               WHERE phase=? AND key=? ORDER BY id""", (phase, key)).fetchall()
        if any(e[4] != FREEZE or e[0] == "running" for e in events):
            raise ValueError("Unreconciled ledger")
        status = events[-1][0] if events else "pending"
        values = [key, status, len(events), round(sum(e[1] for e in events), 6),
                  round(sum(e[2] for e in events), 6), max((e[3] for e in events), default=None)]
        if status == "done":
            record, _ = read_observation(db, key)
            if phase == "observe":
                record.update(record["cycle"] or {})
            else:
                report, = db.execute("SELECT report FROM checks WHERE key=?", (key,)).fetchone()
                record = json.loads(report)
            values.extend(record.get(k) for k in columns[6:])
        else:
            values.extend([None] * (len(columns) - len(values)))
        writer.writerow(values)


if __name__ == "__main__":
    source = Path(sys.argv[1]).resolve() / "ledger.db"
    db = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
    try:
        export(db, sys.argv[2], sys.stdout)
    finally:
        db.close()
