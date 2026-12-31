"""Third implementation of EXP-003, added after the results. Imports nothing from this project.

python -I reference/exp003_recheck.py [PART PARTS]
Rebuilds every world from the panel and compares it with the public table. Neighbours are
counted with bit-sliced adders on packed rows, unlike the engine and the pilot.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
H, W, END = 72, 128, 1024
LEVELS = {"low": 268435456, "base": 1202590843, "high": 2147483648}


def draws(s):
    """The 32-bit generator of the frozen worlds, one draw per cell."""
    out = []
    for _ in range(H * W):
        s = (s ^ (s << 13)) & 0xFFFFFFFF
        s ^= s >> 17
        s = (s ^ (s << 5)) & 0xFFFFFFFF
        out.append(s)
    return np.array(out, dtype=np.uint64).reshape(H, W)


def pack(a):
    """The top bit of word 0 is x = 0."""
    return np.packbits(a, axis=-1).view(">u8").astype(np.uint64)


def unpack(w):
    return np.unpackbits(w.astype(">u8").view(np.uint8), axis=-1)


ONE, TOP = np.uint64(1), np.uint64(63)


def full(a, b, c):
    x = a ^ b
    return x ^ c, (a & b) | (x & c)


def step(w, born, keep):
    west = (w >> ONE) | (np.roll(w, 1, -1) << TOP)
    east = (w << ONE) | (np.roll(w, -1, -1) >> TOP)
    s0, s1 = full(west, w, east)           # three cells of a row
    m0, m1 = west ^ east, west & east      # own row without the centre
    u0, u1, d0, d1 = (np.roll(s, k, -2) for k in (1, -1) for s in (s0, s1))
    b0, c = full(u0, d0, m0)
    t, e = full(u1, d1, m1)
    b1, f = t ^ c, t & c
    b2, b3 = e ^ f, e & f
    bits = (b0, b1, b2, b3)
    new = np.zeros_like(w)
    for counts, mask in ((born, ~w), (keep, w)):
        for n in counts:
            hit = mask.copy()
            for i, b in enumerate(bits):
                hit &= b if n >> i & 1 else ~b
            new |= hit
    return new


def recheck(pairs, rows, end=END):
    """Return the cases whose public row differs, and detections by density."""
    wrong, found = [], dict.fromkeys(LEVELS, 0)
    for rule in sorted({p["rule"] for p in pairs}):
        born, keep = ([int(c) for c in part[1:]] for part in rule.split("/"))
        keys, start = [], []
        for pair in (p for p in pairs if p["rule"] == rule):
            values = draws(pair["seed"])
            for level, cutoff in LEVELS.items():
                keys.append((pair["pair"], level))
                start.append((values < cutoff).astype(np.uint8))
        w = pack(np.array(start))
        streams, seen = [sha256() for _ in keys], [{} for _ in keys]
        cycles = [None] * len(keys)
        for tick in range(end + 1):
            if tick:
                w = step(w, born, keep)
            cells = unpack(w)
            for i in range(len(keys)):
                streams[i].update(sha256(cells[i].tobytes()).digest())
                if cycles[i] is None:
                    entry = seen[i].setdefault(w[i].tobytes(), tick)
                    if entry != tick:
                        cycles[i] = (tick, entry, tick - entry)
        for i, key in enumerate(keys):
            row = rows[key]
            public = tuple(int(row[c]) if row[c] else None for c in ("first_repeat", "entry", "period"))
            if (row["stream_sha256"] != streams[i].hexdigest() or public != (cycles[i] or (None,) * 3)
                    or int(row["initial_on"]) != int(start[i].sum())
                    or int(row["final_on"]) != int(cells[i].sum())):
                wrong.append("-".join(key))
            found[key[1]] += cycles[i] is not None
    return wrong, found


def load():
    pairs = json.loads((DOCS / "003-panel.json").read_text(encoding="utf-8"))["pairs"]
    with (DOCS / "003-results.csv").open(encoding="utf-8", newline="") as file:
        return pairs, {(row["pair"], row["level"]): row for row in csv.DictReader(file)}


def main(part=0, parts=1):
    pairs, rows = load()
    rules = sorted({p["rule"] for p in pairs})[part::parts]
    mine = [p for p in pairs if p["rule"] in rules]
    wrong, found = recheck(mine, rows)
    cases = len(mine) * len(LEVELS)
    print(json.dumps(dict(rules=len(rules), cases=cases, frames=cases * (END + 1),
                          mismatches=wrong, detected=found)))
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main(*map(int, sys.argv[1:])))
