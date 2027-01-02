"""Third implementation of EXP-006, written before any formal result. Imports nothing from this project.

python -I reference/exp006_recheck.py [PROCESSES]     (1 or 2, default 1)
Rebuilds every network and world from the panel, compares them with the public table, then
derives both verdicts from its own repeats and compares them with the public analysis.

A network is a 256 x 256 bit matrix, one row of four 64-bit words per node. A node's count is
the number of ones in (row AND state). All networks of a batch are rewired side by side.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
from hashlib import sha256
import json
from math import comb, isclose
import os
from pathlib import Path
import sys
import time

import numpy as np

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
SIDE, NODES, EDGES = 16, 256, 1024
CUTOFF, END, BATCH, TRIALS, CONTROL_STEPS, ALPHA = 1_202_590_843, 1024, 8, 10, 64, .01
LEVELS = ("lattice", "rewired", "random")
PAIRS = {"degrees": ("rewired", "random"), "grid": ("rewired", "lattice"), "both": ("lattice", "random")}
IDENTITY = ("rule", "level", "seed", "topology_seed")
CONTROLS = ("one_edge_less", "other_network", "birth_at_2", "other_start")
MEASURED = ("actual_steps", "initial_on", "final_on", "repeated", "first_repeat", "entry", "period",
            "stream_sha256", "frames", "components", "largest_degree", *CONTROLS)


def numbers(seeds, count):
    """xorshift32, advanced before each use. One column per seed."""
    s = np.array(seeds, dtype=np.uint32)
    out = np.empty((count, len(s)), dtype=np.uint32)
    for row in out:
        s ^= s << np.uint32(13)
        s ^= s >> np.uint32(17)
        s ^= s << np.uint32(5)
        row[:] = s
    return out


def starts(seeds):
    return (numbers(seeds, NODES) < CUTOFF).T.astype(np.uint8, order="C")


def grid_edges():
    """Node by node: right, then down-left, down and down-right on the torus."""
    y, x = np.divmod(np.arange(NODES), SIDE)
    ends = [(y + down) % SIDE * SIDE + (x + right) % SIDE
            for down, right in ((0, 1), (1, -1), (1, 0), (1, 1))]
    return np.repeat(np.arange(NODES), 4), np.stack(ends, axis=1).ravel()


def connect(a, b):
    """Bit matrices of many edge lists, one list per row."""
    out, world = np.zeros((len(a), NODES, NODES), dtype=bool), np.arange(len(a))[:, None]
    out[world, a, b] = out[world, b, a] = True
    assert (out.sum(axis=(1, 2)) == 2 * EDGES).all() and not out.trace(axis1=1, axis2=2).any()
    return out


def rewired(seeds):
    """Every trial takes edge i, edge j and one bit. All sizes are powers of two, so the highest
    bits of a draw are always in range."""
    a, b = (np.tile(ends, (len(seeds), 1)) for ends in grid_edges())
    linked = connect(a, b)
    draws, world = numbers(seeds, 3 * TRIALS * EDGES), np.arange(len(seeds))
    left, right, turn = draws[::3] >> 22, draws[1::3] >> 22, draws[2::3] >> 31 == 1
    for i, j, flip in zip(left, right, turn):
        p, q, r, s = a[world, i], b[world, i], a[world, j], b[world, j]
        r, s = np.where(flip, s, r), np.where(flip, r, s)
        w = np.flatnonzero((i != j) & (p != s) & (q != r) & ~linked[world, p, s] & ~linked[world, r, q])
        i, j, p, q, r, s = i[w], j[w], p[w], q[w], r[w], s[w]
        linked[w, p, q] = linked[w, q, p] = linked[w, r, s] = linked[w, s, r] = False
        linked[w, p, s] = linked[w, s, p] = linked[w, r, q] = linked[w, q, r] = True
        a[w, i], b[w, i], a[w, j], b[w, j] = p, s, r, q
    assert (linked == connect(a, b)).all()
    return linked


def scattered(seeds):
    """The first 1024 distinct pairs of distinct nodes."""
    draws = (numbers(seeds, 4 * EDGES) >> 24).astype(np.int64)
    out = []
    for a, b in zip(draws[::2].T, draws[1::2].T):
        code = (np.minimum(a, b) * NODES + np.maximum(a, b))[a != b]
        code, place = np.unique(code, return_index=True)
        assert len(code) >= EDGES
        out.append(code[np.argsort(place)[:EDGES]])
    return connect(*np.divmod(np.array(out), NODES))


def networks(cases, seeds):
    out = np.zeros((len(cases), NODES, NODES), dtype=bool)
    for level in LEVELS:
        mine = [i for i, case in enumerate(cases) if case["level"] == level]
        if mine and level == "lattice":
            out[mine] = connect(*(ends[None] for ends in grid_edges()))
        elif mine:
            out[mine] = (rewired if level == "rewired" else scattered)([seeds[i] for i in mine])
    return out


def parse(rule):
    born, keep = rule.removeprefix("G:B").split("/S")
    return tuple({int(n) for n in part.split(",") if n} for part in (born, keep))


def tables(laws):
    """Next value by world, own value and count. Counts that a rule does not name stay off."""
    out = np.zeros((len(laws), 2, NODES), dtype=np.uint8)
    for table, law in zip(out, laws):
        for part, named in zip(table, law):
            part[list(named)] = 1
    return out


def pack(bits):
    """256 bits as four words. The words come first, so one word of every node is contiguous."""
    return np.ascontiguousarray(np.moveaxis(np.packbits(bits, axis=-1).view(np.uint64), -1, 0))


def step(cells, rows, law):
    near = np.bitwise_count(rows & pack(cells)[..., None]).sum(axis=0, dtype=np.intp)
    at = np.arange(len(cells))[:, None] * (2 * NODES) + cells * np.intp(NODES) + near
    return law.ravel()[at]


def parts(linked):
    """Connected parts of one network, flooding with whole rows at once."""
    rows = [int.from_bytes(row.tobytes(), "big") for row in np.packbits(linked, axis=-1)]
    left, found = (1 << NODES) - 1, 0
    while left:
        front, found = left & -left, found + 1
        left ^= front
        while front:
            node = NODES - front.bit_length()
            front ^= 1 << front.bit_length() - 1
            new = rows[node] & left
            left ^= new
            front |= new
    return found


def simulate(cases, end=END, linked=None):
    """Measured columns of every case, from a full run and full-state comparison."""
    if linked is None:
        linked = networks(cases, [case["topology_seed"] for case in cases])
    rows, law = pack(linked), tables([parse(case["rule"]) for case in cases])
    first = cells = starts([case["seed"] for case in cases])
    streams, seen, cycles = [sha256() for _ in cases], [{} for _ in cases], [None] * len(cases)
    for tick in range(end + 1):
        if tick:
            cells = step(cells, rows, law)
        bits = np.packbits(cells, axis=-1)
        for i, stream in enumerate(streams):
            stream.update(sha256(cells[i]).digest())
            if cycles[i] is None:
                entry = seen[i].setdefault(bits[i].tobytes(), tick)
                if entry != tick:
                    cycles[i], seen[i] = (tick, entry, tick - entry), None
    out = {}
    for i, case in enumerate(cases):
        repeat, entry, period = cycles[i] or ("", "", "")
        out[case["key"]] = dict.fromkeys(CONTROLS, "") | dict(
            actual_steps=end, initial_on=int(first[i].sum()), final_on=int(cells[i].sum()),
            repeated=int(cycles[i] is not None), first_repeat=repeat, entry=entry, period=period,
            stream_sha256=streams[i].hexdigest(), frames=end + 1, components=parts(linked[i]),
            largest_degree=int(linked[i].sum(axis=1).max()))
    return out


def later(seed):
    return seed and seed % (2 ** 32 - 1) + 1


def wrong_worlds(cases, linked):
    """The four registered wrong versions as (networks, start, laws)."""
    laws, start = [parse(case["rule"]) for case in cases], starts([case["seed"] for case in cases])
    world = np.arange(len(cases))
    less = linked.copy()
    node = linked.any(axis=2).argmax(axis=1)                 # Lowest node with a neighbour,
    near = linked[world, node].argmax(axis=1)                # and its lowest neighbour.
    less[world, node, near] = less[world, near, node] = False
    other = networks(cases, [later(case["topology_seed"]) for case in cases])
    y, x = np.divmod(np.arange(NODES), SIDE)
    inside = (abs(y[:, None] - y) <= 1) & (abs(x[:, None] - x) <= 1)
    other[[case["level"] == "lattice" for case in cases]] &= inside
    return dict(one_edge_less=(less, start, laws), other_network=(other, start, laws),
                birth_at_2=(linked, start, [(born ^ {2}, keep) for born, keep in laws]),
                other_start=(linked, starts([later(case["seed"]) for case in cases]), laws))


def controls(cases, linked):
    """First step at which each wrong version shows another state, or same."""
    rows, law = pack(linked), tables([parse(case["rule"]) for case in cases])
    right = [starts([case["seed"] for case in cases])]
    for _ in range(CONTROL_STEPS):
        right.append(step(right[-1], rows, law))
    out = {case["key"]: {} for case in cases}
    for name, (other, cells, laws) in wrong_worlds(cases, linked).items():
        rows, law, found = pack(other), tables(laws), ["same"] * len(cases)
        for tick, good in enumerate(right):
            if tick:
                cells = step(cells, rows, law)
            for i in np.flatnonzero((good != cells).any(axis=1)):
                found[i] = tick if found[i] == "same" else found[i]
        for case, value in zip(cases, found):
            out[case["key"]][name] = value
    return out


def work(cases):
    linked = networks(cases, [case["topology_seed"] for case in cases])
    own, picked = simulate(cases, linked=linked), [case["detailed"] for case in cases]
    if any(picked):
        for key, found in controls([case for case in cases if case["detailed"]], linked[picked]).items():
            own[key] |= found
    return own


def text(value):
    return "" if value is None else str(value)


def compare(cases, rows, own):
    """Problems between the panel, the public rows and this run, one line each."""
    copies, known = Counter(row["key"] for row in rows), {case["key"]: case for case in cases}
    wrong = [f"{key}: {copies[key]} public rows" for key in known if copies[key] != 1]
    wrong += [f"{key}: not in panel" for key in copies.keys() - known.keys()]
    for row in rows:
        key = row["key"]
        if key not in known:
            continue
        # A missing case is reported as missing. It must not carry a measurement.
        found = ({"status": "done"} | own[key] if key in own
                 else {"status": "missing"} | dict.fromkeys(MEASURED, ""))
        mine = {c: known[key][c] for c in IDENTITY} | found
        wrong += [f"{key}: {column} public {row.get(column)!r}, here {text(value)!r}"
                  for column, value in mine.items() if row.get(column) != text(value)]
    return wrong


def state(row):
    if row is None:
        return "missing"
    if not row["repeated"]:
        return "not_detected"
    if row["period"] == 1:
        return "fixed_nonempty" if row["final_on"] else "fixed_empty"
    return "period_2" if row["period"] == 2 else "period_3_or_more"


def judge(diffs):
    """One difference per rule, exact two-sided sign test, and the mean must point the same way."""
    up, down = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n, mean = up + down, sum(diffs) / len(diffs)
    p = min(1, 2 * sum(comb(n, k) for k in range(max(up, down), n + 1)) / 2 ** n)
    yes, no = p <= ALPHA and up > down and mean > 0, p <= ALPHA and up < down and mean < 0
    return dict(complete=True, verdict="supported" if yes else "contradicted" if no else "undecided",
                rules=len(diffs), positive=up, negative=down, zero=len(diffs) - n, mean=mean, sign_p=p)


def analyse(cases, own):
    """The registered numbers, from this run only. Cases without a public result are None."""
    worlds = {}
    for case in cases:
        worlds.setdefault(case["level"], {}).setdefault(case["rule"], []).append(own.get(case["key"]))

    def whole(pair):
        return all(row is not None for level in pair for group in worlds[level].values() for row in group)

    def share(group, end):
        return sum(row["first_repeat"] != "" and row["first_repeat"] <= end for row in group) / len(group)

    def contrast(name, end=END):
        a, b = PAIRS[name]
        if not whole((a, b)):
            return dict(pair=[a, b], complete=False, verdict="not_computed")
        return dict(pair=[a, b], **judge([share(group, end) - share(worlds[b][rule], end)
                                          for rule, group in worlds[a].items()]))

    def turnover(name):
        """Worlds by end state at the first arrangement minus the second, for rules that moved
        up, moved down or stayed level in the number of detected repeats."""
        a, b = PAIRS[name]
        if not whole((a, b)):
            return None
        out = {"more": {}, "fewer": {}, "equal": {}}
        for rule, group in worlds[a].items():
            change = share(group, END) - share(worlds[b][rule], END)
            into = out["more" if change > 0 else "fewer" if change < 0 else "equal"]
            into["rules"] = into.get("rules", 0) + 1
            for rows, sign in ((group, 1), (worlds[b][rule], -1)):
                for row in rows:
                    into[state(row)] = into.get(state(row), 0) + sign
        return out
    lists = {level: [row for group in worlds[level].values() for row in group] for level in LEVELS}
    done = {level: [row for row in rows if row] for level, rows in lists.items()}
    picked = [row for rows in done.values() for row in rows if row["other_start"] != ""]
    both = contrast("both")
    del both["verdict"]                                      # No prediction, so no verdict.
    return json.loads(json.dumps(dict(
        experiment="EXP-006", end=END, alpha=ALPHA,
        missing=sum(len(lists[level]) - len(done[level]) for level in LEVELS),
        primary=contrast("degrees"), secondary=contrast("grid"),
        controls=dict(cases=len(picked), told_apart={
            name: sum(row[name] != "same" for row in picked) for name in CONTROLS}),
        descriptive=dict(
            lattice_random=both,
            detected={level: sum(row["repeated"] for row in rows) for level, rows in done.items()},
            end_state={level: Counter(map(state, rows)) for level, rows in lists.items()},
            end_state_change={name: turnover(name) for name in PAIRS},
            disconnected={level: sum(row["components"] > 1 for row in rows) for level, rows in done.items()},
            windows={end: {name: contrast(name, end).get("mean") for name in PAIRS}
                     for end in (128, 256, 512, END)}))))


def differ(mine, public, at=""):
    """Both analyses must hold the same fields and values. Only a written note is ignored."""
    if isinstance(mine, dict) and isinstance(public, dict):
        return [line for key in dict.fromkeys((*mine, *public)) if key != "note"
                for line in differ(mine.get(key, "nothing"), public.get(key, "nothing"), f"{at}.{key}")]
    numbers = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (mine, public))
    same = (isclose(mine, public, rel_tol=1e-9, abs_tol=1e-15) if numbers
            else type(mine) is type(public) and mine == public)
    return [] if same else [f"analysis{at}: public {public}, here {mine}"]


def load():
    """The frozen panel, whose SHA-256 is printed in the design page."""
    payload = (DOCS / "006-panel.json").read_bytes()
    panel = json.loads(payload)
    if sha256(payload).hexdigest() not in (DOCS / "006.md").read_text(encoding="utf-8"):
        raise SystemExit("The panel is not the registered one")
    assert (panel["cutoff"], panel["end"]) == (CUTOFF, END)
    assert panel["topologies"] == dict(lattice=[SIDE, SIDE], rewired=[SIDE, SIDE], random=[NODES])
    groups = Counter((case["rule"], case["level"]) for case in panel["cases"])
    assert len(groups) == 3 * 512 and set(groups.values()) == {4}
    return panel["cases"]


def public():
    """The published table and analysis. Nothing is computed while either is absent."""
    paths = [DOCS / name for name in ("006-results.csv", "006-analysis.json")]
    absent = [str(path) for path in paths if not path.is_file()]
    if absent:
        raise SystemExit(f"Absent, nothing to recheck: {', '.join(absent)}")
    with paths[0].open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file)), json.loads(paths[1].read_text(encoding="utf-8"))


def yield_cpu():
    """Below-normal priority. Child processes inherit it."""
    if os.name == "nt":
        api = ctypes.WinDLL("kernel32")
        api.GetCurrentProcess.restype = ctypes.c_void_p
        api.SetPriorityClass(ctypes.c_void_p(api.GetCurrentProcess()), 0x4000)
    else:
        os.nice(10)


def main(processes=1):
    if not 1 <= processes <= 2:
        raise SystemExit("PROCESSES must be 1 or 2")
    begun = time.perf_counter()
    yield_cpu()
    cases, (rows, analysis) = load(), public()
    missing = {row["key"] for row in rows if row.get("status") == "missing"}
    run, size = [case for case in cases if case["key"] not in missing], 12 * BATCH
    own = {}
    with ProcessPoolExecutor(processes) as pool:
        for part in pool.map(work, [run[i:i + size] for i in range(0, len(run), size)]):
            own |= part
    wrong = compare(cases, rows, own)
    mine = analyse(cases, own)
    wrong += differ(mine, analysis)
    print(json.dumps(dict(
        worlds=len(own), frames=sum(row["frames"] for row in own.values()), missing=len(missing),
        mismatches=len(wrong), first=wrong[:20],
        not_compared=sorted(set(rows[0] if rows else ()) - {"key", "status", *IDENTITY, *MEASURED}),
        primary=mine["primary"], secondary=mine["secondary"], detected=mine["descriptive"]["detected"],
        told_apart=mine["controls"]["told_apart"], seconds=round(time.perf_counter() - begun, 1)), indent=1))
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main(*map(int, sys.argv[1:])))
