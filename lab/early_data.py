"""New 3D worlds to learn from and to be tested on. Teaching material, never research evidence.

python -m lab.early_data make SIDE FIRST LAST OUTPUT.csv   rules FIRST to LAST - 1 of open or a held-out panel
python -m lab.early_data check OUTPUT.csv EVERY SHIFT   independent replay of every EVERY-th row, from SHIFT
Rules come from the EXP-004 population, never from a published study. One seed per rule and shape.
Only worlds that have not repeated by step CUT are kept as rows. The others are counted.
"""
import csv
import json
from random import Random
import sys
import time

import numpy as np

from . import batch, exp004, panels, worlds
from .sampler import draw
from reference import volume_reference as ref

COLUMNS = ("key", "rule", "level", "seed", "first_repeat", "entry", "period")
ANSWER = COLUMNS[4:]
STARTS = {"open": 2026125101, "P1": 2026125102, "P1-seeds": 2026125103, "starts": 2026125104}
END, CUT = exp004.END, 16


def rules(side, count):
    """Drawn evenly from the population until enough unseen rules of this side are found."""
    every, rng, out, seen = exp004.population(), Random(STARTS[side]), [], set()
    while len(out) < count:
        rule = exp004.rule(*every[draw(rng, len(every))])
        name = panels.family(rule)
        if name not in seen and panels.side(rule) == side and name not in panels.exposed():
            seen.add(name)
            out.append(rule)
    return out


def cases(side, count):
    """Besides open and a panel such as P1 there are two mixed kinds of test:

    P1-seeds   rules of the panel with seeds that training rows already used
    starts     rules that training used, with new seeds
    """
    rng, panel = Random(STARTS[side] + 50), side.split("-")[0]
    if side in ("open", panel) and side != "starts":
        return [dict(key=f"{side}-{r + 1:05}-{level}", rule=rule, level=level, seed=1 + draw(rng, 2**32 - 1))
                for r, rule in enumerate(rules(side, count)) for level in exp004.SHAPES]
    from . import early
    with open(early.DOCS / "early/open.csv", encoding="ascii", newline="") as file:
        known = [r for r in csv.DictReader(file) if early.part(r["rule"]) == "train"]
    used = {level: [int(r["seed"]) for r in known if r["level"] == level] for level in exp004.SHAPES}
    chosen = list(dict.fromkeys(r["rule"] for r in known))[:count] if side == "starts" else rules(panel, count)
    return [dict(key=f"{side}-{r + 1:05}-{level}", rule=rule, level=level,
                 seed=1 + draw(rng, 2**32 - 1) if side == "starts" else used[level][draw(rng, len(used[level]))])
            for r, rule in enumerate(chosen) for level in exp004.SHAPES]


def first_return(states):
    """(first repeat, entry, period) from whole states, or None when none happens by the end."""
    seen = {}
    for tick, state in enumerate(states):
        key = np.packbits(state).tobytes()
        if key in seen:
            return tick, seen[key], tick - seen[key]
        seen[key] = tick


def make(side, first, last, output):
    """Write the rows and return how many worlds were left out because they had repeated by CUT."""
    if side.split("-")[0] in panels.sealed():
        raise PermissionError(f"Open {side} for a committed design first")
    drawn, left_out = cases(side, last)[first * len(exp004.SHAPES):], 0
    if side == "open":
        panels.for_choice(c["rule"] for c in drawn)
    writer = csv.DictWriter(output, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for n, case in enumerate(drawn):
        found = first_return(worlds.replay(worlds.law(exp004.world(case)), END))
        if found and found[0] <= CUT:
            left_out += 1
        else:
            writer.writerow(dict(case, **dict(zip(ANSWER, found or ("", "", "")))))
        rest(n)
    return dict(worlds=len(drawn), repeated_by_cut=left_out)


def again(row):
    """The same answer from the independent reference."""
    shape = exp004.SHAPES[row["level"]]
    start = ref.initial(int(row["seed"]), exp004.LEGACY_CUTOFF, shape)
    found = first_return(exp004.replay(start, exp004.around(shape), *exp004.counts(row["rule"]), END))
    return [str(v) for v in found] if found else ["", "", ""]


def rest(n):
    while n % 64 == 0 and batch.pressure("."):
        time.sleep(5)


if __name__ == "__main__":
    batch.lower_priority()
    what, *args = sys.argv[1:]
    clock = time.process_time()
    if what == "make":
        with open(args[3], "w", encoding="ascii", newline="") as file:
            out = make(args[0], int(args[1]), int(args[2]), file)
    else:
        with open(args[0], encoding="ascii", newline="") as file:
            lines = list(csv.DictReader(file))[int(args[2])::int(args[1])]
        wrong = []
        for n, line in enumerate(lines):
            if again(line) != [line[c] for c in ANSWER]:
                wrong.append(line["key"])
            rest(n)
        out = dict(checked=len(lines), wrong=wrong)
    print(json.dumps(dict(out, cpu_s=round(time.process_time() - clock, 1))))
