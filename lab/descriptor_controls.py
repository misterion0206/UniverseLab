"""Known inputs for the descriptors. Calibration only: none of these may count as a discovery.

python -m lab.descriptor_controls SEEDS_FROM COUNT     confusion table and verdicts as JSON
"""
from collections import Counter, defaultdict
import json
import sys
import time

import numpy as np

from . import batch, engine
from .descriptors import NUMBERS, describe

LIFE = "B3/S23"
GLIDER = np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]], np.uint8)
BLINKER = np.array([[1, 1, 1]], np.uint8)
BLOCK = np.ones((2, 2), np.uint8)
PULSAR = np.zeros((13, 13), np.uint8)
for r in (0, 5, 7, 12):
    PULSAR[r, [2, 3, 4, 8, 9, 10]] = PULSAR[[2, 3, 4, 8, 9, 10], r] = 1


def put(grid, shape, y, x):
    h, w = shape.shape
    grid[np.ix_((y + np.arange(h)) % grid.shape[0], (x + np.arange(w)) % grid.shape[1])] |= shape
    return grid


def evolve(grid, steps, rule=LIFE, closed=False):
    """closed cuts the torus open, which is the artefact a border leaves."""
    lut, out = engine.table(rule), [grid]
    for _ in range(steps):
        state = out[-1]
        if closed:
            wide = np.pad(state, 1)
            around = sum(np.roll(wide, d, (0, 1)) for d in
                         ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)))[1:-1, 1:-1]
            out.append(lut[9 * state + around] if lut.ndim == 1 else lut[state, around])
        else:
            out.append(engine.grid_step(state, lut))
    return np.stack(out)


def spaced(rng, shape, piece, gap):
    """Copies of one piece far enough apart never to meet."""
    grid = np.zeros(shape, np.uint8)
    for y in range(0, shape[0] - gap + 1, gap):
        for x in range(0, shape[1] - gap + 1, gap):
            if rng.random() < 0.6:
                put(grid, piece, y + 1, x + 1)
    return grid if grid.any() else put(grid, piece, 1, 1)


def soup(rng, shape, density=0.28):
    return (rng.random(shape) < density).astype(np.uint8)


def shuffled(rng, a):
    """Same density at every step, all arrangement destroyed."""
    return np.stack([rng.permutation(s.ravel()).reshape(s.shape) for s in a])


# name: (what a correct tool may say, how to make it)
CONTROLS = {
    "empty": ({"static"}, lambda r, s: np.zeros((40, *s), np.uint8)),
    "still blocks": ({"static"}, lambda r, s: evolve(spaced(r, s, BLOCK, 8), 40)),
    "period 2": ({"periodic"}, lambda r, s: evolve(spaced(r, s, BLINKER, 8), 40)),
    "period 3": ({"periodic"}, lambda r, s: evolve(put(np.zeros(s, np.uint8), PULSAR, 9, 9), 40)),
    "period 30": ({"periodic"}, lambda r, s: np.stack([soup(np.random.default_rng([int(k), t % 30]), s)
                                                     for k in [r.integers(2**31)] for t in range(70)])),
    "glider": ({"moving"}, lambda r, s: evolve(put(np.zeros(s, np.uint8), GLIDER, *r.integers(0, 30, 2)), 40)),
    "glider fleet": ({"moving"}, lambda r, s: evolve(spaced(r, s, GLIDER, 12), 40)),
    "shifted soup": ({"moving"}, lambda r, s: (lambda a: np.stack([np.roll(a, (t, 2 * t), (0, 1)) for t in range(40)]))(soup(r, s))),
    "noise": ({"noise"}, lambda r, s: np.stack([soup(r, s) for _ in range(40)])),
    "sparse noise": ({"noise"}, lambda r, s: np.stack([soup(r, s, 0.03) for _ in range(40)])),
    "shuffled life": ({"noise"}, lambda r, s: shuffled(r, evolve(soup(r, s), 100)[60:])),
    "life": ({"structured"}, lambda r, s: evolve(soup(r, s), 100)[60:]),
    "two scales": ({"structured"}, lambda r, s: evolve(np.kron(soup(r, (s[0] // 4, s[1] // 4)), np.ones((4, 4), np.uint8)), 40)),
    "cut border": ({"artefact"}, lambda r, s: evolve(soup(r, s), 100, "B2/S", True)[60:]),
    "drawn frame": ({"artefact"}, lambda r, s: framed(np.stack([soup(r, s) for _ in range(40)]))),
    "enlarged noise": ({"artefact"}, lambda r, s: np.stack([np.kron(soup(r, (s[0] // 4, s[1] // 4)), np.ones((4, 4), np.uint8)) for _ in range(40)])),
    # Order in space without time, and time without space. No label fits, and saying so is right.
    "fresh clumps": ({"unknown"}, lambda r, s: np.stack([(clouds(r, s)) for _ in range(40)])),
    "slow mixing": ({"unknown"}, lambda r, s: np.stack(list(_mixing(r, s)))),
    # On some sizes this rule provably returns to its start, so an exact repeat is also right.
    "additive rule": ({"unknown", "periodic"}, lambda r, s: evolve(soup(r, s, 0.5), 40, "B1357/S1357")),
}
# The truth is beyond what the window can show. Listed so that nobody reads the label as an answer.
BLIND = {
    "period 90, window 70": ("periodic", lambda r, s: np.stack([soup(r, s) for _ in range(70)])),
    "cut border, quiet rule": ("artefact", lambda r, s: evolve(soup(r, s), 100, LIFE, True)[60:]),
}


def framed(a):
    a[:, 0] = a[:, -1] = a[:, :, 0] = a[:, :, -1] = 1
    return a


def clouds(rng, shape):
    f = rng.random(shape)
    for axis in (0, 1):
        f = sum(np.roll(f, k, axis) for k in (-1, 0, 1))
    return (f > np.quantile(f, 0.72)).astype(np.uint8)


def _mixing(rng, shape):
    """Cells keep their value for a while but have no arrangement in space."""
    state = soup(rng, shape)
    for _ in range(40):
        state = np.where(rng.random(shape) < 0.2, soup(rng, shape), state).astype(np.uint8)
        yield state


def confusion(seeds, shapes=((72, 128), (48, 48))):
    table, wrong, blind, kept = defaultdict(Counter), [], defaultdict(Counter), defaultdict(list)
    for c, (name, (right, make)) in enumerate([*CONTROLS.items(), *BLIND.items()]):
        for shape in shapes:
            for seed in seeds:
                while batch.pressure("."):   # Interactive work on this machine comes first.
                    time.sleep(5)
                found = describe(make(np.random.default_rng([seed, c]), shape), seed)
                if name in BLIND:
                    blind[f"{name} (truth: {right})"][found["label"]] += 1
                    continue
                table[name][found["label"]] += 1
                kept[name, shape].append({n: found[n] for n in NUMBERS})
                if found["label"] not in right:
                    wrong.append(dict(control=name, shape=shape, seed=seed, label=found["label"],
                                      gain=found["gain"], order=found["order"], seam=[round(v, 2) for v in found["seam"]]))
    return dict(table={k: dict(v) for k, v in table.items()}, wrong=wrong,
                blind={k: dict(v) for k, v in blind.items()}, numbers=numbers(kept, shapes, seeds))


def above(ours, theirs):
    """Chance that one of ours is larger than one of theirs. 0.5 means the number cannot tell them apart."""
    a, b = np.array(ours)[:, None], np.array(theirs)[None]
    return float(((a > b) + 0.5 * (a == b)).mean())


def numbers(kept, shapes, seeds):
    """What each single number can and cannot do, including where it misleads."""
    out = {}
    drift = defaultdict(list)
    for seed in seeds:
        a = evolve(soup(np.random.default_rng([seed, 99]), shapes[0]), 30)
        one, two = describe(a, seed), describe(np.roll(a, (5, 3), (1, 2)), seed)
        for n in NUMBERS:
            drift[n].append(abs(one[n] - two[n]))
    for n in NUMBERS:
        life = {s: [v[n] for v in kept["life", s]] for s in shapes}
        mixed = {s: [v[n] for v in kept["shuffled life", s]] for s in shapes}
        out[n] = dict(life_over_shuffled=[round(above(life[s], mixed[s]), 3) for s in shapes],
                      life_over_noise=[round(above(life[s], [v[n] for v in kept["noise", s]]), 3) for s in shapes],
                      life_median=[round(float(np.median(life[s])), 4) for s in shapes],
                      shuffled_median=[round(float(np.median(mixed[s])), 4) for s in shapes],
                      change_when_moved=round(max(drift[n]), 6))
    return out


EXACT = ("empty", "still blocks", "period 2", "period 3", "period 30", "glider", "glider fleet", "shifted soup")


def judge(found):
    """The fixed conditions of docs/descriptors/PROTOCOL.md, in its order."""
    def share(names):
        right = [(found["table"][n].get(label, 0) if label in CONTROLS[n][0] else 0)
                 for n in names for label in found["table"][n]]
        return sum(right) / sum(sum(found["table"][n].values()) for n in names)
    ordered = [v for n in ("arrangement", "clumping", "gain") for v in found["numbers"][n]["life_over_shuffled"]]
    return {
        "1 exact classes, all right": share(EXACT) == 1,
        "2 shuffled never structured": found["table"]["shuffled life"].get("structured", 0) == 0,
        "3 structure seen, 0.90": min(share([n]) for n in ("life", "two scales")) >= 0.9,
        "4 drawings 0.95, borders 0.80": min(share([n]) for n in ("drawn frame", "enlarged noise")) >= 0.95
                                         and share(["cut border"]) >= 0.8,
        "5 noise 0.95": min(share([n]) for n in ("noise", "sparse noise")) >= 0.95,
        "6 unknown 0.90": min(share([n]) for n in ("fresh clumps", "slow mixing", "additive rule")) >= 0.9,
        "7 ranked above shuffled, 0.95": min(ordered) >= 0.95,
    }


if __name__ == "__main__":
    batch.lower_priority()
    start, count = map(int, sys.argv[1:3])
    result = confusion(range(start, start + count))
    print(json.dumps(dict(seeds=[start, start + count - 1], passed=judge(result), **result), indent=1))
