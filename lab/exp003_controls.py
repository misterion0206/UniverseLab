"""Negative controls for the EXP-003 evidence. Read-only, not part of the frozen design.

python -m lab.exp003_controls FOLDER > docs/experiments/003-controls.json
A check that accepts a wrong law proves nothing, so each preselected case is
replayed with a dead border and with a neighbouring density.
"""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

from .exp003 import CUTOFFS, pilot_initial
from .exp003_batch import CELL_STEPS, preflight, read_observation
from reference import universe_pilot as pilot


def dead_border(state, lut):
    """The pilot rule on a plane whose outside is always off."""
    a = np.pad(state, 1)
    total = sum(a[1 + y:a.shape[0] - 1 + y, 1 + x:a.shape[1] - 1 + x]
                for y in (-1, 0, 1) for x in (-1, 0, 1)) - state
    return lut[total + 9 * state]


def first_mismatch(state, lut, step, stream, end=CELL_STEPS):
    """First step whose recorded digest rejects this replay, or None."""
    for tick in range(end + 1):
        if tick:
            state = step(state, lut)
        if sha256(state.tobytes()).digest() != stream[32 * tick:32 * (tick + 1)]:
            return tick
    return None


def controls(row, stream):
    lut, levels = pilot.lookup(row["rule"]), list(CUTOFFS)
    start = pilot_initial(row["seed"], row["cutoff"])
    other = CUTOFFS[levels[(levels.index(row["level"]) + 1) % 3]]
    return dict(right_law=first_mismatch(start, lut, pilot.advance, stream),
                dead_border=first_mismatch(start, lut, dead_border, stream),
                other_density=first_mismatch(pilot_initial(row["seed"], other), lut,
                                             pilot.advance, stream))


def main(folder):
    rows, _ = preflight()
    rows = [row for row in rows if row["scalar_check"]]
    source = Path(folder).resolve() / "ledger.db"
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
        cases = {row["key"]: controls(row, read_observation(db, row)[1]) for row in rows}
    print(json.dumps(dict(
        note="Added after the freeze. Value is the first rejecting step, null means accepted.",
        steps=CELL_STEPS, cases=cases), indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
