"""Known inputs for lab/descriptors2.py. Calibration only, never a discovery.

python -m lab.descriptor_controls2 SEEDS_FROM COUNT [EXTRA.py]     labels and verdicts as JSON

The first version passed on its own inputs and failed on those of an independent reviewer. So the
reviewer's inputs are here too, and EXTRA.py can add inputs written by someone else after the freeze.
It must define CONTROLS in the form used below.
"""
from collections import Counter, defaultdict
import importlib.util
import json
import sys
import time

import numpy as np

from . import batch
from .descriptor_controls import CONTROLS as FIRST, clouds, evolve, soup, spaced, GLIDER
from .descriptors2 import describe

SHAPES, STEPS = ((72, 128), (64, 64)), 40
PARTS = dict(exact=1.0, seen=0.9)   # Smallest share right. Part "never" allows no false find at all.
FINDS = {"structured", "moving", "periodic", "static"}


def frames(make):
    return lambda r, s: np.stack([make(r, s, t) for t in range(STEPS)]).astype(np.uint8)


def flipped(a, rng, share):
    return np.where(rng.random(a.shape) < share, 1 - a, a).astype(np.uint8)


def density_map(r, s, t):
    return r.random(s) < .3 + .2 * np.sin(2 * np.pi * np.arange(s[1]) / s[1])


def tiles(tall, wide, turnover):
    """Cells painted as rectangles that do not line up with the array. Nothing interacts."""
    def make(r, s):
        small = r.random((s[0] // tall, s[1] // wide)) < .3
        out = []
        for _ in range(STEPS):
            small = np.where(r.random(small.shape) < turnover, r.random(small.shape) < .3, small)
            out.append(np.roll(np.kron(small, np.ones((tall, wide))), (1, 1), (0, 1)))
        return np.stack(out).astype(np.uint8)
    return make


def walker(r, s):
    a = np.zeros((STEPS, *s), np.uint8)
    at = r.integers(0, s, 2)
    for t in range(STEPS):
        a[t, at[0] % s[0], at[1] % s[1]] = 1
        at = at + r.integers(-1, 2, 2)
    return a


def rows(r, s, t):
    """Every row repeats its left neighbour with chance 0.8. New at every step."""
    fresh, keep = r.random(s) < .3, r.random(s) < .8
    for x in range(1, s[1]):
        fresh[:, x] = np.where(keep[:, x], fresh[:, x - 1], fresh[:, x])
    return fresh


def checker(r, s, t):
    return np.add.outer(np.arange(s[0]), np.arange(s[1]) + t) % 2


# name: (part, labels that are right, how to make it)
CONTROLS = {name: ("exact" if right <= {"static", "periodic", "moving"} else "seen" if right == {"structured"} else "never",
                   right, make) for name, (right, make) in FIRST.items()} | {
    "moving stripes": ("exact", {"moving"}, lambda r, s: (lambda k: np.stack(
        [np.add.outer(np.arange(s[0]), np.arange(s[1]) + t) % 8 < k for t in range(STEPS)]).astype(np.uint8))(
        int(r.integers(2, 5)))),
    "checkerboard, 2 % flips": ("seen", {"structured"}, lambda r, s: flipped(frames(checker)(r, s), r, .02)),
    "life, 5 % flips": ("seen", {"structured"}, lambda r, s: flipped(FIRST["life"][1](r, s), r, .05)),
    "gliders, 2 % flips": ("seen", {"structured"}, lambda r, s: flipped(evolve(spaced(r, s, GLIDER, 12), STEPS), r, .02)),
    "density by place": ("never", {"noise"}, frames(density_map)),
    "density by time": ("never", {"noise"}, frames(lambda r, s, t: r.random(s) < (.15, .45)[t % 2])),
    "density ramp": ("never", {"noise"}, frames(lambda r, s, t: r.random(s) < .1 + .01 * t)),
    "clumps, density by time": ("never", {"unknown"}, frames(
        lambda r, s, t: clouds(r, s) | (soup(r, s, .3) if t % 2 else 0))),
    "rows, fresh": ("never", {"unknown"}, frames(rows)),
    "soup, 2 % flips": ("never", {"unknown", "noise"}, lambda r, s: flipped(np.stack([soup(r, s)] * STEPS), r, .02)),
    "tiles off the grid, fresh": ("never", {"artefact"}, tiles(4, 4, 1.0)),
    "tiles off the grid, slow": ("never", {"artefact"}, tiles(4, 4, .2)),
    "stretched cells, slow": ("never", {"artefact"}, tiles(1, 2, .2)),
    "one cell walking": ("never", {"unknown", "noise"}, walker),
    "noise, one repeat": ("never", {"noise"}, lambda r, s: (lambda a: np.concatenate([a[:1], a[:-1]]))(
        np.stack([soup(r, s) for _ in range(STEPS)]))),
}
# On a side that is a power of two this rule provably dies out, on others it may return.
CONTROLS["additive rule"] = ("never", {"unknown", "periodic", "static"}, FIRST["additive rule"][1])
# Real structure the tool is known to miss or to misname. Counted, never required.
LIMITS = {
    "life, 20 % flips": ({"structured"}, lambda r, s: flipped(FIRST["life"][1](r, s), r, .2)),
    "cut border, quiet rule": ({"artefact"}, lambda r, s: evolve(soup(r, s), 100, "B3/S23", True)[60:]),
    "period 90, window 70": ({"periodic"}, lambda r, s: np.stack([soup(r, s) for _ in range(70)])),
}


def outside(path):
    spec = importlib.util.spec_from_file_location("outside", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {f"outside: {name}": entry for name, entry in module.CONTROLS.items()}


def measure(seeds, controls):
    table, wrong = defaultdict(Counter), []
    for name, entry in (controls | {n: ("limit", *v) for n, v in LIMITS.items()}).items():
        part, right, make = entry
        for shape in SHAPES:
            for seed in seeds:
                while batch.pressure("."):
                    time.sleep(5)
                rng = np.random.default_rng([seed, *name.encode()])
                found = describe(make(rng, shape), seed)
                table[f"{name} | {shape[0]}x{shape[1]}"][found["label"]] += 1
                if found["label"] not in right:
                    wrong.append(dict(control=name, shape=shape, seed=seed, label=found["label"], seam=found["seam"],
                                      null=found["null"]))
    return {k: dict(v) for k, v in table.items()}, wrong


def judge(table, controls):
    """Every control at every size must pass by itself. Nothing is averaged over sizes or kinds."""
    failed = []
    for key, labels in table.items():
        name = key.rsplit(" | ", 1)[0]
        if name not in controls:
            continue
        part, right, _ = controls[name]
        total = sum(labels.values())
        false_find = sum(labels.get(v, 0) for v in FINDS - right) / total
        hit = sum(labels.get(v, 0) for v in right) / total
        if false_find > 0 if part == "never" else hit < PARTS[part]:
            failed.append(f"{key}: {labels}")
    return failed


if __name__ == "__main__":
    batch.lower_priority()
    start, count = map(int, sys.argv[1:3])
    controls = CONTROLS | (outside(sys.argv[3]) if len(sys.argv) > 3 else {})
    table, wrong = measure(range(start, start + count), controls)
    print(json.dumps(dict(seeds=[start, start + count - 1], failed=judge(table, controls), table=table, wrong=wrong),
                     indent=1))
