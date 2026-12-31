"""Third implementation of EXP-004, added after the results. Imports nothing from this project.

python -I reference/exp004_recheck.py [PROCESSES]     (1 to 3, default 3)
Rebuilds every world from the panel, compares it with the public table, then derives the
verdicts from its own repeats and compares them with the public analysis. Each x row is one
unsigned integer. The 27 cells of a block are counted with bit-sliced adders and the law is
applied by a multiplexer on the count bits.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
from hashlib import sha256
import json
from math import comb, isclose, prod
import os
from pathlib import Path
import sys
import time

import numpy as np

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
SHAPES = {"small": (8, 8, 8), "flat": (8, 16, 32), "base": (16, 16, 16)}
CUTOFF, END, BATCH, CONTROL_STEPS = 600_000_000, 1024, 24, 64
PAIRS = {"size": ("small", "base"), "count": ("small", "flat"), "form": ("flat", "base")}
COLUMNS = ("rule", "level", "seed", "status", "actual_steps", "frames", "stream_sha256", "repeated",
           "first_repeat", "entry", "period", "initial_on", "final_on")
VARIANTS = ("open_boundary", "birth_at_4", "birth_edge")


def starts(seeds, shape):
    """xorshift32, advanced before each comparison. One column of draws per world."""
    s = np.array(seeds, dtype=np.uint32)
    on = np.empty((int(np.prod(shape)), len(seeds)), dtype=np.uint8)
    for cell in on:
        s ^= s << np.uint32(13)
        s ^= s >> np.uint32(17)
        s ^= s << np.uint32(5)
        cell[:] = s < CUTOFF
    return on.T.reshape(-1, *shape)


def pack(cells):
    """One integer per x row. The top bit is x = 0."""
    width = cells.shape[-1] // 8
    return np.packbits(cells, axis=-1).view(f">u{width}")[..., 0].astype(f"u{width}")


def unpack(w):
    size = w.dtype.itemsize
    return np.unpackbits(w.astype(f">u{size}")[..., None].view(np.uint8), axis=-1)


def parse(rule):
    born, keep = rule.removeprefix("3D:B").split("/S")
    return tuple({int(n) for n in part.split(",") if n} for part in (born, keep))


def tables(laws, dtype):
    """Masks by block total. The total includes the cell itself, so survival is offset by one."""
    full = np.iinfo(dtype).max
    born, keep = (np.zeros((32, len(laws), 1, 1), dtype) for _ in range(2))
    for i, (b, s) in enumerate(laws):
        born[list(b), i] = full
        keep[[n + 1 for n in s], i] = full
    return born, born ^ keep


def add(a, b, c):
    x = a ^ b
    return x ^ c, (a & b) | (x & c)


def step(w, table, wrap=True):
    def move(a, by, axis):
        out = np.roll(a, by, axis)
        if not wrap:
            edge = [slice(None)] * a.ndim
            edge[axis] = 0 if by > 0 else -1
            out[tuple(edge)] = 0
        return out

    one, last = w.dtype.type(1), w.dtype.type(w.dtype.itemsize * 8 - 1)
    west, east = w >> one, w << one
    if wrap:
        west, east = west | (w << last), east | (w >> last)
    a0, a1 = add(west, w, east)                                       # 0 to 3 along x
    p0, c = add(a0, move(a0, 1, -1), move(a0, -1, -1))                # 0 to 9 with y
    t, d = add(a1, move(a1, 1, -1), move(a1, -1, -1))
    p1, e = t ^ c, t & c
    p2, p3 = d ^ e, d & e
    planes, c, d = [], np.zeros_like(w), np.zeros_like(w)             # 0 to 27 with z
    for p in (p0, p1, p2, p3):
        s, up = add(p, move(p, 1, -2), move(p, -1, -2))
        s, over = add(s, c, d)
        planes.append(s)
        c, d = up, over
    planes.append(c | d)                                              # both would need 32 cells
    born, change = table
    leaves = born ^ (change & w)
    for bit in planes:
        low, high = leaves[::2], leaves[1::2]
        leaves = low ^ ((low ^ high) & bit)
    return leaves[0]


def simulate(cases, end=END, wrap=True):
    """Public columns of every case, from a full run and full-state comparison."""
    out = {}
    for level, shape in SHAPES.items():
        mine = [case for case in cases if case["level"] == level]
        if not mine:
            continue
        first = starts([case["seed"] for case in mine], shape)
        w = pack(first)
        table = tables([parse(case["rule"]) for case in mine], w.dtype)
        streams, seen = [sha256() for _ in mine], [{} for _ in mine]
        cycles = [None] * len(mine)
        for tick in range(end + 1):
            if tick:
                w = step(w, table, wrap)
            cells = unpack(w)
            for i, stream in enumerate(streams):
                stream.update(sha256(cells[i].tobytes()).digest())
                if cycles[i] is None:
                    entry = seen[i].setdefault(w[i].tobytes(), tick)
                    if entry != tick:
                        cycles[i], seen[i] = (tick, entry, tick - entry), None
        for i, case in enumerate(mine):
            repeat, entry, period = cycles[i] or ("", "", "")
            out[case["key"]] = dict(
                rule=case["rule"], level=level, seed=case["seed"], status="done", actual_steps=end,
                frames=end + 1, stream_sha256=streams[i].hexdigest(), repeated=int(cycles[i] is not None),
                first_repeat=repeat, entry=entry, period=period,
                initial_on=int(first[i].sum()), final_on=int(cells[i].sum()))
    return out


def controls(cases):
    """First step at which three of the registered wrong laws differ. The other seed is not public."""
    out = {case["key"]: dict.fromkeys((*VARIANTS, "other_start"), "") for case in cases}
    for level, shape in SHAPES.items():
        mine = [case for case in cases if case["level"] == level and case["detailed"]]
        if not mine:
            continue
        laws = [parse(case["rule"]) for case in mine]
        start = pack(starts([case["seed"] for case in mine], shape))
        edge = [(b - {26} if max(b) == 26 else b | {max(b) + 1}, s) for b, s in laws]
        wrong = dict(open_boundary=(laws, False), birth_at_4=([(b ^ {4}, s) for b, s in laws], True),
                     birth_edge=(edge, True))
        truth = tables(laws, start.dtype)
        for name, (other, wrap) in wrong.items():
            table, good, bad = tables(other, start.dtype), start, start
            found = ["same"] * len(mine)
            for tick in range(1, CONTROL_STEPS + 1):
                good, bad = step(good, truth), step(bad, table, wrap)
                for i in np.flatnonzero((good != bad).any(axis=(1, 2))):
                    if found[i] == "same":
                        found[i] = tick
            for case, value in zip(mine, found):
                out[case["key"]][name] = value
    return out


def compare(cases, rows, own):
    """Problems between the panel, the public rows and this run, one line each."""
    copies = Counter(row["key"] for row in rows)
    keys = [case["key"] for case in cases]
    wrong = [f"{key}: {copies[key]} public rows" for key in keys if copies[key] != 1]
    wrong += [f"{key}: not in panel" for key in copies.keys() - set(keys)]
    for row in rows:
        for column, value in own.get(row["key"], {}).items():
            if column != "other_start" and row[column] != str(value):
                wrong.append(f"{row['key']}: {column} public {row[column]!r}, here {str(value)!r}")
    return wrong


def judge(diffs, equal=False, alpha=.01, margin=.05, margin_alpha=.025, stake=.7):
    up, down = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n, mean = up + down, sum(diffs) / len(diffs)
    sign = min(1, 2 * sum(comb(n, k) for k in range(max(up, down), n + 1)) / 2 ** n)

    def reject(side, bound):
        """side +1 rejects mean <= bound, side -1 rejects mean >= bound."""
        return min(1, 1 / prod(1 + side * stake * (d - bound) for d in diffs))
    p = dict(below_upper=reject(-1, margin), above_lower=reject(1, -margin),
             above_upper=reject(1, margin), below_lower=reject(-1, -margin))
    if equal:
        yes = max(p["below_upper"], p["above_lower"]) <= margin_alpha
        no = min(p["above_upper"], p["below_lower"]) <= margin_alpha
    else:
        yes = sign <= alpha and up > down and mean > 0
        no = sign <= alpha and up < down and mean < 0
    # The design names no multiplier. The first run here used 1.95996 and differed in the fifth decimal.
    half = 1.96 * float(np.std(diffs, ddof=1)) / len(diffs) ** .5
    return dict(verdict="supported" if yes else "contradicted" if no else "undecided", rules=len(diffs),
                positive=up, negative=down, zero=len(diffs) - n, mean=mean, sign_p=sign, margin_p=p,
                approximate_interval=[mean - half, mean + half])


def analyse(cases, own):
    """The registered numbers, from this run only."""
    def rates(level, end):
        hits = {}
        for case in cases:
            if case["level"] == level:
                repeat = own[case["key"]]["first_repeat"]
                hits.setdefault(case["rule"], []).append(repeat != "" and repeat <= end)
        return {rule: sum(seen) / len(seen) for rule, seen in hits.items()}

    def diffs(name, end=END):
        a, b = (rates(level, end) for level in PAIRS[name])
        return [a[rule] - b[rule] for rule in a]

    def state(row):
        if not row["repeated"]:
            return "not_detected"
        if row["period"] == 1:
            return "fixed_nonempty" if row["final_on"] else "fixed_empty"
        return "period_2" if row["period"] == 2 else "period_3_or_more"
    ends = {level: Counter(state(row) for row in own.values() if row["level"] == level) for level in SHAPES}
    picked = [own[case["key"]] for case in cases if case["detailed"]]
    return dict(
        primary=judge(diffs("size")),
        secondary=dict(count=judge(diffs("count")), form=judge(diffs("form"), equal=True)),
        controls=dict(cases=len(picked),
                      told_apart={name: sum(row[name] != "same" for row in picked) for name in VARIANTS}),
        descriptive=dict(
            detected={level: sum(row["repeated"] for row in own.values() if row["level"] == level)
                      for level in SHAPES},
            end_state={level: dict(count) for level, count in ends.items()},
            windows={str(end): {name: sum(d := diffs(name, end)) / len(d) for name in PAIRS}
                     for end in (128, 256, 512, 1024)}))


def differ(mine, public, at=""):
    """Every number here must be in the public analysis. Extra public fields are ignored."""
    if isinstance(mine, dict):
        if not isinstance(public, dict):
            return [f"analysis{at}: missing"]
        return [line for key, value in mine.items() for line in differ(value, public.get(key), f"{at}.{key}")]
    if isinstance(mine, list):
        if not isinstance(public, list) or len(public) != len(mine):
            return [f"analysis{at}: public {public}, here {mine}"]
        return [line for i, value in enumerate(mine) for line in differ(value, public[i], f"{at}[{i}]")]
    same = (isclose(mine, public, rel_tol=1e-9, abs_tol=1e-15)
            if isinstance(mine, (int, float)) and isinstance(public, (int, float)) else mine == public)
    return [] if same else [f"analysis{at}: public {public}, here {mine}"]


def load():
    panel = json.loads((DOCS / "004-panel.json").read_text(encoding="utf-8"))
    assert (panel["cutoff"], panel["end"]) == (CUTOFF, END)
    assert {level: tuple(shape) for level, shape in panel["shapes_zyx"].items()} == SHAPES
    with (DOCS / "004-results.csv").open(encoding="utf-8", newline="") as file:
        return panel["cases"], list(csv.DictReader(file))


def work(cases):
    extra = controls(cases)
    return {key: row | extra[key] for key, row in simulate(cases).items()}


def yield_cpu():
    """Below-normal priority. Child processes inherit it."""
    if os.name == "nt":
        api = ctypes.WinDLL("kernel32")
        api.GetCurrentProcess.restype = ctypes.c_void_p
        api.SetPriorityClass(ctypes.c_void_p(api.GetCurrentProcess()), 0x4000)
    else:
        os.nice(10)


def main(processes=3):
    if not 1 <= processes <= 3:
        raise SystemExit("PROCESSES must be 1 to 3")
    begun = time.perf_counter()
    yield_cpu()
    cases, rows = load()
    rules = list(dict.fromkeys(case["rule"] for case in cases))
    chunks = [set(rules[i:i + BATCH]) for i in range(0, len(rules), BATCH)]
    own = {}
    with ProcessPoolExecutor(processes) as pool:
        for part in pool.map(work, [[c for c in cases if c["rule"] in chunk] for chunk in chunks]):
            own |= part
    wrong = compare(cases, rows, own)
    mine = analyse(cases, own)
    public = json.loads((DOCS / "004-analysis.json").read_text(encoding="utf-8"))
    wrong += differ(mine, public)
    print(json.dumps(dict(
        rules=len(rules), worlds=len(own), frames=sum(row["frames"] for row in own.values()),
        mismatches=len(wrong), first=wrong[:20],
        verdicts={"primary": mine["primary"]["verdict"],
                  **{name: result["verdict"] for name, result in mine["secondary"].items()}},
        detected=mine["descriptive"]["detected"], told_apart=mine["controls"]["told_apart"],
        seconds=round(time.perf_counter() - begun, 1)), indent=1))
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main(*map(int, sys.argv[1:])))
