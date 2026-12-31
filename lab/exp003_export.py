"""Emit the public EXP-003 table from the local ledger. Read-only, no frames.

python -m lab.exp003_export FOLDER > docs/experiments/003-results.csv
"""
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import sys

from .exp003_batch import preflight, read_observation

COLUMNS = ("pair", "level", "world", "status", "observe_attempts", "verify_attempts",
           "observe_cpu_s", "verify_cpu_s", "elapsed_s", "peak_bytes", "actual_steps",
           "initial_on", "final_on", "first_repeat", "entry", "period", "stream_sha256",
           "frames", "cells")


def export(db, rows, design, output):
    writer = csv.DictWriter(output, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        key = row["key"]
        line, done = dict(pair=row["pair"], level=row["level"]), {}
        elapsed, peaks = 0, []
        for phase in ("observe", "verify"):
            events = db.execute("""SELECT status,cpu,elapsed,peak,design FROM attempts
                                   WHERE phase=? AND key=? ORDER BY id""", (phase, key)).fetchall()
            if any(e[0] in ("running", "failed") or e[4] != design for e in events):
                raise ValueError(f"Unreconciled ledger: {key}")
            done[phase] = bool(events) and events[-1][0] == "done"
            line[phase + "_attempts"] = len(events)
            line[phase + "_cpu_s"] = round(sum(e[1] for e in events), 6)
            elapsed += sum(e[2] for e in events)
            peaks += [e[3] for e in events if e[3]]
        line.update(elapsed_s=round(elapsed, 6), peak_bytes=max(peaks, default=None),
                    status="done" if all(done.values()) else "missing")
        if done["observe"]:
            record, _ = read_observation(db, row)  # Refuses damaged digests.
            line.update({k: record[k] for k in
                         ("world", "actual_steps", "initial_on", "final_on", "stream_sha256")})
            line.update(record["cycle"] or {})
        if done["verify"]:
            report, = db.execute("SELECT report FROM checks WHERE key=?", (key,)).fetchone()
            line.update(json.loads(report))
        writer.writerow(line)


def main(folder):
    rows, design = preflight()
    source = Path(folder).resolve() / "ledger.db"
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
        export(db, rows, design, sys.stdout)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.stdout.reconfigure(newline="\n")
    main(sys.argv[1])
