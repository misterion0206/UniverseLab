"""Third implementation of EXP-005, written before any formal result. Imports nothing from this project.

python -I reference/exp005_recheck.py [PROCESSES]     (1 or 2, default 1)
Rebuilds every world from the panel, compares it with the public table, then derives the
verdict from its own fields and compares it with the public analysis.

The first species is kept as a = 1 - u. Then both species obey the same line,
    ds/dt = D (sum of four neighbours) - (4 D + loss) s + (1 - a) v^2,  loss = F for a, F + k for v.
A Runge-Kutta method gives the same numbers for a and for 1 - u apart from rounding, so this is the
registered method in another form. Worlds share the last axis and the border is one ghost cell.

Rounding differs here, so numbers are compared within NEAR and digests are not compared. Over all
128 calibration worlds the largest difference from the recorded numbers was 6e-12. NEAR is more
than a thousand times that and far below every registered threshold. It was fixed before any formal
result. A world that amplifies rounding beyond NEAR is listed as a mismatch, to be judged by hand.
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
SIDE, END, SNAPSHOTS = 48, 1024, (0, 16, 64, 256, 1024)
DIFFUSION, GRAINS = (160_000, 80_000), {"coarse": 16, "fine": 4}
RUNS = {"step": 4, "half": 8}                       # Time steps in one tick.
BAR, TOLERANCE, ALPHA, CONTROL_TICKS = .01, 1e-3, .01, 16
NEAR, BATCH = 1e-8, 8
IDENTITY = ("set", "feed", "kill", "level", "seed")
CONTROLS = ("open_boundary", "kill_plus", "other_start")
MEASURED = ("actual_steps", *(f"{run}_spread_{t}" for run in RUNS for t in SNAPSHOTS), "halving_gap",
            "split_tick", "reference_gap", "reference_spread", *CONTROLS)
# Each stage lists (earlier slope, weight). The last line of a method holds the final weights.
RK4 = ((), ((0, 1 / 2),), ((1, 1 / 2),), ((2, 1),), ((0, 1 / 6), (1, 1 / 3), (2, 1 / 3), (3, 1 / 6)))
DORMAND_PRINCE = (
    (), ((0, 1 / 5),), ((0, 3 / 40), (1, 9 / 40)), ((0, 44 / 45), (1, -56 / 15), (2, 32 / 9)),
    ((0, 19372 / 6561), (1, -25360 / 2187), (2, 64448 / 6561), (3, -212 / 729)),
    ((0, 9017 / 3168), (1, -355 / 33), (2, 46732 / 5247), (3, 49 / 176), (4, -5103 / 18656)),
    ((0, 35 / 384), (2, 500 / 1113), (3, 125 / 192), (4, -2187 / 6784), (5, 11 / 84)))


def start(seed, level):
    """xorshift32, advanced before each use. Blocks of u by rows, then blocks of v."""
    grain = GRAINS[level]
    blocks = SIDE // grain
    drawn = []
    for _ in range(2 * blocks * blocks):
        seed = (seed ^ (seed << 13)) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed = (seed ^ (seed << 5)) & 0xFFFFFFFF
        drawn.append(seed / 2 ** 32)
    u, v = np.kron(np.reshape(drawn, (2, blocks, blocks)), np.ones((1, grain, grain)))
    return np.stack((1 - u, v))


def starts(cases):
    return np.stack([start(case["seed"], case["level"]) for case in cases], axis=-1)


class Solver:
    """All worlds of one batch under one method. Axes: species, y, x, world."""

    def __init__(self, cases, method, steps, wrap=True, kill=0):
        self.state = starts(cases)
        self.stages, self.weights, self.h, self.wrap = method[:-1], method[-1], 1 / steps, wrap
        self.steps = steps
        feed, kill = (np.array([case[name] for case in cases]) + more for name, more in
                      (("feed", 0), ("kill", kill)))
        loss = np.stack((feed, feed + kill))[:, None, None]
        spread = np.reshape(DIFFUSION, (2, 1, 1, 1))
        self.fade = np.broadcast_to((4 * spread + loss) / 1e6, self.state.shape).copy()
        self.spread = np.broadcast_to(spread / 1e6, self.state.shape).copy()
        self.slopes = [np.empty_like(self.state) for _ in self.stages]
        self.sum, self.part = np.empty_like(self.state), np.empty_like(self.state)
        self.made = np.empty_like(self.state[0])
        self.wide = np.empty((2, SIDE + 2, SIDE + 2, len(cases)))

    def slope(self, here, out):
        w, part, made = self.wide, self.part, self.made
        w[:, 1:-1, 1:-1] = here
        # A closed border repeats the edge cell, so nothing flows through it.
        low, high = (-2, 1) if self.wrap else (1, -2)
        w[:, 0], w[:, -1] = w[:, low], w[:, high]
        w[:, :, 0], w[:, :, -1] = w[:, :, low], w[:, :, high]
        np.add(w[:, :-2, 1:-1], w[:, 2:, 1:-1], out=out)
        out += w[:, 1:-1, :-2]
        out += w[:, 1:-1, 2:]
        out *= self.spread
        out -= np.multiply(here, self.fade, out=part)
        np.subtract(1, here[0], out=made)
        made *= here[1]
        made *= here[1]
        out[0] += made
        out[1] += made

    def mix(self, pairs):
        np.copyto(self.sum, self.state)
        for i, weight in pairs:
            self.sum += np.multiply(self.slopes[i], self.h * weight, out=self.part)
        return self.sum

    def tick(self):
        for _ in range(self.steps):
            for pairs, out in zip(self.stages, self.slopes):
                self.slope(self.mix(pairs), out)
            self.mix(self.weights)
            self.state, self.sum = self.sum, self.state


def apart(a, b):
    """Largest cell difference in each world."""
    found = np.abs(a - b).max(axis=(0, 1, 2))
    if not np.isfinite(found).all():
        raise ValueError("Field left the finite range")
    return found


def simulate(cases, end=END, wrap=True, kill=0):
    """Measured columns of every case up to the last step. wrap and kill build wrong worlds."""
    runs = {name: Solver(cases, RK4, steps, wrap, kill) for name, steps in RUNS.items()}
    other = Solver(cases, DORMAND_PRINCE, RUNS["step"], wrap, kill)
    out = [dict.fromkeys(CONTROLS, "") | dict(actual_steps=end, split_tick="") for _ in cases]
    gap, reference, early = np.zeros(len(cases)), np.zeros(len(cases)), {}
    for tick in range(end + 1):
        if tick:
            for solver in (*runs.values(), other):
                solver.tick()
        now = apart(runs["step"].state, runs["half"].state)
        gap = np.maximum(gap, now)
        for i in np.flatnonzero(now > TOLERANCE):
            out[i]["split_tick"] = out[i]["split_tick"] or tick
        if tick in SNAPSHOTS:
            reference = np.maximum(reference, apart(runs["half"].state, other.state))
            for name, solver in runs.items():
                for row, value in zip(out, solver.state[1].std(axis=(0, 1))):
                    row[f"{name}_spread_{tick}"] = float(value)
            if tick <= CONTROL_TICKS:
                early[tick] = runs["half"].state.copy()
    last = other.state[1].std(axis=(0, 1))
    for i, row in enumerate(out):
        row.update(halving_gap=float(gap[i]), reference_gap=float(reference[i]),
                   reference_spread=float(last[i]))
    picked = [i for i, case in enumerate(cases) if case["detailed"]]
    for name, found in controls([cases[i] for i in picked], {t: s[..., picked] for t, s in early.items()}):
        for i, value in zip(picked, found):
            out[i][name] = float(value)
    return {case["key"]: row for case, row in zip(cases, out)}


def controls(cases, right):
    """Largest distance of three wrong worlds from the right ones at the snapshots up to tick 16."""
    if not cases:
        return
    later = [case | {"seed": case["seed"] % (2 ** 32 - 1) + 1} for case in cases]
    for name, rows, change in (("open_boundary", cases, dict(wrap=False)),
                               ("kill_plus", cases, dict(kill=1000)), ("other_start", later, {})):
        wrong, found = Solver(rows, DORMAND_PRINCE, RUNS["step"], **change), np.zeros(len(cases))
        for tick in range(max(right) + 1):
            if tick:
                wrong.tick()
            if tick in right:
                found = np.maximum(found, apart(wrong.state, right[tick]))
        yield name, found


def agree(text, value):
    """Measured numbers within NEAR, everything else letter by letter."""
    if not isinstance(value, float):
        return text == str(value)
    try:
        return abs(float(text) - value) <= NEAR
    except (TypeError, ValueError):
        return False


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
        wrong += [f"{key}: {column} public {row.get(column)!r}, here {str(value)!r}"
                  for column, value in mine.items() if not agree(row.get(column), value)]
    wrong += [f"{key}: reference_gap {row['reference_gap']} had to stop the batch" for key, row in own.items()
              if row["split_tick"] == "" and row["reference_gap"] > TOLERANCE]
    return wrong


def judge(cases, own, run, bar=BAR, tick=END):
    """One difference per setting: share of coarse worlds with structure minus share of fine ones."""
    if any(case["key"] not in own for case in cases):
        return dict(complete=False, verdict="not_computed")
    seen = {}
    for case in cases:
        seen.setdefault(case["set"], {level: [] for level in GRAINS})[case["level"]].append(
            own[case["key"]][f"{run}_spread_{tick}"] > bar)
    diffs = [sum(s["coarse"]) / len(s["coarse"]) - sum(s["fine"]) / len(s["fine"]) for s in seen.values()]
    up, down = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n, mean = up + down, sum(diffs) / len(diffs)
    p = min(1, 2 * sum(comb(n, k) for k in range(max(up, down), n + 1)) / 2 ** n)
    yes, no = p <= ALPHA and up > down and mean > 0, p <= ALPHA and up < down and mean < 0
    return dict(complete=True, verdict="supported" if yes else "contradicted" if no else "undecided",
                settings=len(diffs), positive=up, negative=down, zero=len(diffs) - n, mean=mean, sign_p=p)


def analyse(cases, own):
    """The registered numbers, from this run only. Cases without a public result are left out."""
    step, half = (judge(cases, own, run) for run in RUNS)
    both = {step["verdict"], half["verdict"]}
    verdict = (both.pop() if len(both) == 1
               else "depends_on_time_step" if both == {"supported", "contradicted"} else "undecided")
    done = [own[case["key"]] | {"level": case["level"]} for case in cases if case["key"] in own]
    picked = [row for row in done if row["open_boundary"] != ""]

    def kept(row, name):
        return row[name] > BAR
    return json.loads(json.dumps(dict(
        experiment="EXP-005", end=END, alpha=ALPHA, structure=BAR, tolerance=TOLERANCE,
        missing=len(cases) - len(done), verdict=verdict, steps_agree=step["verdict"] == half["verdict"],
        primary=step, halved=half,
        numerics=dict(
            largest_halving_gap=max((row["halving_gap"] for row in done), default=None),
            beyond_tolerance=sum(row["halving_gap"] > TOLERANCE for row in done),
            largest_reference_gap=max((row["reference_gap"] for row in done), default=None),
            class_changed_by_halving=sum(
                kept(row, f"step_spread_{END}") != kept(row, f"half_spread_{END}") for row in done),
            class_changed_by_reference=sum(
                kept(row, f"half_spread_{END}") != kept(row, "reference_spread") for row in done)),
        controls=dict(cases=len(picked), told_apart={
            name: sum(row[name] > TOLERANCE for row in picked) for name in CONTROLS}),
        descriptive=dict(
            structured={level: {run: sum(kept(row, f"{run}_spread_{END}") for row in done
                                         if row["level"] == level) for run in RUNS} for level in GRAINS},
            other_bars={bar: judge(cases, own, "step", bar) for bar in (.001, .05)},
            tick_256=judge(cases, own, "step", tick=256)))))


def differ(mine, public, at=""):
    """Both analyses must hold the same fields and values. Only a written note is ignored."""
    if isinstance(mine, dict) and isinstance(public, dict):
        return [line for key in dict.fromkeys((*mine, *public)) if key != "note"
                for line in differ(mine.get(key, "nothing"), public.get(key, "nothing"), f"{at}.{key}")]
    numbers = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (mine, public))
    same = (isclose(mine, public, rel_tol=1e-9, abs_tol=NEAR if ".largest_" in at else 1e-15)
            if numbers else type(mine) is type(public) and mine == public)
    return [] if same else [f"analysis{at}: public {public}, here {mine}"]


def load():
    """The frozen panel, whose SHA-256 is printed in the design page."""
    payload = (DOCS / "005-panel.json").read_bytes()
    panel = json.loads(payload)
    if sha256(payload).hexdigest() not in (DOCS / "005.md").read_text(encoding="utf-8"):
        raise SystemExit("The panel is not the registered one")
    assert panel["end"] == END and panel["shape_yx"] == [SIDE, SIDE] and panel["grains"] == GRAINS
    assert tuple(panel["diffusion"]) == DIFFUSION and panel["substeps"] == list(RUNS.values())
    groups = Counter((case["set"], case["level"]) for case in panel["cases"])
    assert len(groups) == 128 and set(groups.values()) == {2}
    return panel["cases"]


def public():
    """The published table and analysis. Nothing is computed while either is absent."""
    paths = [DOCS / name for name in ("005-results.csv", "005-analysis.json")]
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
    run = [case for case in cases if case["key"] not in missing]
    own = {}
    with ProcessPoolExecutor(processes) as pool:
        for part in pool.map(simulate, [run[i:i + BATCH] for i in range(0, len(run), BATCH)]):
            own |= part
    wrong = compare(cases, rows, own)
    mine = analyse(cases, own)
    wrong += differ(mine, analysis)
    print(json.dumps(dict(
        worlds=len(own), missing=len(missing), mismatches=len(wrong), first=wrong[:20],
        largest_difference=max((abs(float(row[c]) - own[row["key"]][c]) for row in rows if row["key"] in own
                                for c in MEASURED if isinstance(own[row["key"]][c], float)
                                and agree(row.get(c), own[row["key"]][c])), default=None),
        not_compared=sorted(set(rows[0] if rows else ()) - {"key", "status", *IDENTITY, *MEASURED}),
        verdict=mine["verdict"], step=mine["primary"], half=mine["halved"], numerics=mine["numerics"],
        structured=mine["descriptive"]["structured"], told_apart=mine["controls"]["told_apart"],
        seconds=round(time.perf_counter() - begun, 1)), indent=1))
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main(*map(int, sys.argv[1:])))
