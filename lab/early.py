"""First question for a model of our own: a 3D world has not repeated by step 16. Will it by step 1024?

Answers come from the published EXP-004 table and from new worlds made by lab/early_data.py. What a
predictor may see is rebuilt from the rule and the seed, 16 steps long, and nothing later is ever
computed here. Rules are split by lab/panels.py, so a test rule was never open to any choice.

python -m lab.early        build training and development rows, fit the simple opponents, print their scores
"""
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np

from . import batch, exp004, panels
from .volume import VolumeWorld, step, table

CUT, END, COUNTS = 16, 1024, 27
DEVELOP = 20              # Percent of the open families kept for choosing settings.
DOCS = Path(__file__).resolve().parents[1] / "docs"
OPEN = ("experiments/004-results.csv", "early/open.csv")
GROUPS = {"rule": slice(0, 2 * COUNTS), "shape": slice(2 * COUNTS, 2 * COUNTS + 2),
          "path": slice(2 * COUNTS + 2, None)}


def bits(rule):
    born, survive = exp004.counts(rule)
    out = np.zeros((2, COUNTS), bool)
    out[0, born], out[1, survive] = True, True
    return out


def part(rule):
    """train, develop or the name of a held-out panel. Whole families stay together."""
    side = panels.side(rule)
    if side != "open":
        return side
    place = int(sha256(f"UL-051 v1 {panels.family(rule)}".encode()).hexdigest(), 16) % 100
    return "develop" if place < DEVELOP else "train"


def features(rule, states):
    """Numbers a predictor may see. Anything after step CUT is dropped before the first calculation."""
    a = np.asarray(states[:CUT + 1], np.uint8)
    if len(a) != CUT + 1:
        raise ValueError(f"{CUT + 1} states are needed")
    flat = a.reshape(len(a), -1).astype(bool)
    density, flips = flat.mean(1), (flat[1:] != flat[:-1]).mean(1)
    apart = [float((flat[-1] != flat[-1 - lag]).mean()) for lag in range(2, 9)]
    last, p = a[-1].astype(float), density[-1]
    alike = [float((last * np.roll(last, 1, axis)).mean() - p * p) for axis in range(a.ndim - 1)]
    return np.array([*bits(rule).ravel(), np.log2(flat.shape[1]), np.log2(min(a.shape[1:])),
                     *density, *flips, *apart, float((flat[-1] != flat[:-1]).mean(1).min()),
                     float(np.mean(alike)), float(flat.any(0).mean()), float(flat.all(0).mean())])


def start(row):
    """The first CUT steps of one published world."""
    world = VolumeWorld(row["rule"], int(row["seed"]), shape_zyx=exp004.SHAPES[row["level"]])
    a, lut, out = world.initial(), table(row["rule"]), []
    for _ in range(CUT):
        out.append(a)
        a = step(a, lut)
    return np.stack([*out, a])


def examples(which):
    """Rows of one part: (features, answers, family of each row, keys). Panel rows need an opened panel."""
    if which.split("-")[0] in panels.sealed():
        raise PermissionError(f"{which} stays closed until its design is committed and the opening recorded")
    x, y, groups, keys = [], [], [], []
    for name in OPEN if which in ("train", "develop") else (f"early/{which}.csv",):
        with open(DOCS / name, encoding="utf-8", newline="") as file:
            lines = [r for r in csv.DictReader(file) if r.get("status", "done") == "done"
                     and part(r["rule"]) == ("train" if which == "starts" else which.split("-")[0])]
        if which in ("train", "develop"):
            panels.for_choice(r["rule"] for r in lines)
        for row in lines:
            first = int(row["first_repeat"]) if row["first_repeat"] else None
            states = start(row)
            seen = len({s.tobytes() for s in states}) <= CUT
            if seen != (first is not None and first <= CUT):
                raise ValueError(f"Rebuilt start disagrees with the table: {row['key']}")
            if not seen:
                x.append(features(row["rule"], states))
                y.append(first is not None)
                groups.append(panels.family(row["rule"]))
                keys.append(row["key"])
    return np.array(x), np.array(y, float), np.array(groups), keys


# Opponents. Each fit takes training rows and returns a function from features to probabilities.
def base_rate(x, y, _=None):
    rate = float(y.mean())
    return lambda z: np.full(len(z), rate)


def quiet(z):
    first = GROUPS["path"].start + CUT + 1                  # Flips follow the CUT + 1 densities.
    return z[:, first + CUT - 4:first + CUT].mean(1)


def fixed_rule(x, y, _=None):
    """Few changing cells lately means a repeat. The threshold is the best one in training."""
    v, best = quiet(x), None
    for edge in np.quantile(v, np.linspace(.02, .98, 49)):
        low = v <= edge
        rates = [(y[m].sum() + 1) / (m.sum() + 2) for m in (low, ~low)]
        found = loss(np.where(low, *rates), y), edge, rates
        best = min(best or found, found)
    return lambda z: np.where(quiet(z) <= best[1], *best[2])


def scale(x):
    middle, spread = x.mean(0), x.std(0)
    spread[spread < 1e-9] = 1
    return lambda z: (z - middle) / spread


def logistic(x, y, penalty=1.0):
    fix = scale(x)
    a = np.c_[np.ones(len(x)), fix(x)]
    w, ridge = np.zeros(a.shape[1]), penalty * np.eye(a.shape[1])
    ridge[0, 0] = 1e-6
    for _ in range(50):
        p = 1 / (1 + np.exp(-a @ w))
        move = np.linalg.solve(a.T @ (a * (p * (1 - p))[:, None]) + ridge, a.T @ (y - p) - ridge @ w)
        w += move
        if np.abs(move).max() < 1e-8:
            break
    return lambda z: 1 / (1 + np.exp(-np.c_[np.ones(len(z)), fix(z)] @ w))


def nearest(x, y, k=15, part=500):
    fix, rate = scale(x), float(y.mean())
    a = fix(x)
    own = (a ** 2).sum(1)

    def guess(z):
        out = []
        for b in np.array_split(fix(z), max(1, len(z) // part)):
            far = own - 2 * b @ a.T                    # The square of b itself does not change the order.
            near = np.argpartition(far, k - 1, 1)[:, :k]
            out.append((y[near].sum(1) + 2 * rate) / (k + 2))      # Two rows' worth of the base rate.
        return np.concatenate(out)
    return guess


def trees(x, y, setting=(100, 3, .1), leaf=10):
    """Boosted trees on log loss, written here. Splits are tried at up to 15 quantiles of a column."""
    rounds, depth, rate = setting
    edges = [np.unique(np.quantile(c, np.linspace(0, 1, 17)[1:-1])) for c in x.T]
    width = 16
    place = np.stack([np.searchsorted(e, c, "left") for e, c in zip(edges, x.T)], 1)    # x <= edge k when place <= k.
    place += width * np.arange(x.shape[1])
    valid = np.stack([np.arange(width) < len(e) for e in edges])

    def table(rows, weight):
        flat = np.bincount(place[rows].ravel(), np.repeat(weight, x.shape[1]), width * x.shape[1])
        return flat.reshape(-1, width).cumsum(1)

    def grow(rows, slope, bend, left):
        G, H = slope[rows].sum(), bend[rows].sum()
        if left:
            g, h, n = (table(rows, w) for w in (slope[rows], bend[rows], np.ones(len(rows))))
            gain = g ** 2 / (h + 1) + (G - g) ** 2 / (H - h + 1) - G ** 2 / (H + 1)
            gain[~valid | (n < leaf) | (n > len(rows) - leaf)] = 0
            c, k = divmod(int(gain.argmax()), width)
            if gain[c, k] > 1e-6:
                m = x[rows, c] <= edges[c][k]
                return c, edges[c][k], *(grow(rows[part], slope, bend, left - 1) for part in (m, ~m))
        return G / (H + 1)

    def read(tree, z):
        if not isinstance(tree, tuple):
            return np.full(len(z), tree)
        return np.where(z[:, tree[0]] <= tree[1], read(tree[2], z), read(tree[3], z))

    first = np.log(y.mean() / (1 - y.mean()))
    score, forest = np.full(len(y), first), []
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-score))
        forest.append(grow(np.arange(len(y)), y - p, p * (1 - p), depth))
        score += rate * read(forest[-1], x)
    return lambda z: 1 / (1 + np.exp(-first - rate * sum(read(t, z) for t in forest)))


OPPONENTS = {"base rate": (base_rate, (None,)), "fixed rule": (fixed_rule, (None,)),
             "logistic": (logistic, (.3, 1, 3, 10, 30, 100, 300)), "nearest": (nearest, (5, 10, 15, 25, 50)),
             "trees": (trees, [(200, 4, .1), (300, 5, .05), (400, 4, .05), (600, 5, .03), (300, 6, .05),
                               (600, 6, .03)])}


def loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def score(p, y):
    """Log loss, squared error, and the chance that a repeating world is ranked above another."""
    order = np.sort(p[y == 0])
    above = (np.searchsorted(order, p[y == 1], "left") + np.searchsorted(order, p[y == 1], "right")) / 2
    said = p >= .5
    return dict(log_loss=loss(p, y), squared=float(((p - y) ** 2).mean()), ranked=float(above.mean() / len(order)),
                found=float(said[y == 1].mean()), false_alarms=float(said[y == 0].mean()))


def calibration(p, y, bins=10):
    """Ten equal groups from lowest to highest answer: (rows, mean answer, share that repeated)."""
    return [(len(g), float(p[g].mean()), float(y[g].mean())) for g in np.array_split(np.argsort(p, kind="stable"), bins)]


if __name__ == "__main__":
    batch.lower_priority()
    clock, out = time.process_time(), {}
    (x, y, g, k), (X, Y, G, K) = examples("train"), examples("develop")
    out["rows"] = {n: dict(worlds=len(b), repeated=int(b.sum()), rules=len(set(c)))
                   for n, b, c in (("train", y, g), ("develop", Y, G))}
    out["features_sha256"] = sha256(np.round(np.r_[x, X], 9).astype("<f8").tobytes()).hexdigest()
    out["build_cpu_s"], out["opponents"] = time.process_time() - clock, {}
    for name, (fit, choices) in OPPONENTS.items():
        clock = time.process_time()
        tried = [(score(fit(x, y, c)(X), Y), c) for c in choices]
        best = min(tried, key=lambda t: t[0]["log_loss"])
        out["opponents"][name] = dict(best[0], choice=best[1], cpu_s=time.process_time() - clock)
    json.dump(out, sys.stdout, indent=1)
    print()
