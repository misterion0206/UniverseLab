"""First question for a model of our own: a 3D world has not repeated by step 16. Will it by step 1024?

Answers come from the published, twice computed EXP-004 table. What a predictor may see is rebuilt
from the rule and the seed, 16 steps long, and nothing later is ever computed here.

python -m lab.early        build training and development rows, fit the simple opponents, print their scores
"""
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np

from . import batch, exp004
from .volume import VolumeWorld, step, table

CUT, END, COUNTS = 16, 1024, 27
PARTS = (("train", 60), ("develop", 20), ("test", 20))
DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
GROUPS = {"rule": slice(0, 2 * COUNTS), "shape": slice(2 * COUNTS, 2 * COUNTS + 2),
          "path": slice(2 * COUNTS + 2, None)}


def bits(rule):
    born, survive = exp004.counts(rule)
    out = np.zeros((2, COUNTS), bool)
    out[0, born], out[1, survive] = True, True
    return out


def family(rule):
    """A rule and its twin with on and off exchanged are one family, so they never sit on two sides."""
    b = bits(rule)
    return min(b.tobytes(), (~b[::-1, ::-1]).tobytes())


def part(rule):
    place, edge = int(sha256(b"UL-051 v1" + family(rule)).hexdigest(), 16) % 100, 0
    for name, share in PARTS:
        edge += share
        if place < edge:
            return name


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


def examples(which, opened=False):
    """Rows of one part: (features, answers, family of each row, keys). Test rows need opened=True."""
    if which == "test" and not opened:
        raise PermissionError("Test rows stay closed until the design is committed")
    x, y, groups, keys = [], [], [], []
    with open(DOCS / "004-results.csv", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["status"] != "done" or part(row["rule"]) != which:
                continue
            first = int(row["first_repeat"]) if row["first_repeat"] else None
            states = start(row)
            seen = len({s.tobytes() for s in states}) <= CUT
            if seen != (first is not None and first <= CUT):
                raise ValueError(f"Rebuilt start disagrees with the published table: {row['key']}")
            if not seen:
                x.append(features(row["rule"], states))
                y.append(first is not None)
                groups.append(family(row["rule"]).hex())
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


def nearest(x, y, k=15):
    fix, rate = scale(x), float(y.mean())
    a = fix(x)

    def guess(z):
        far = ((fix(z)[:, None] - a[None]) ** 2).sum(2)
        near = np.argsort(far, 1, kind="stable")[:, :k]
        return (y[near].sum(1) + 2 * rate) / (k + 2)        # Two rows' worth of the base rate.
    return guess


def trees(x, y, rounds=100, depth=3, rate=.1, leaf=10):
    """Boosted trees on log loss, written here. Splits are tried at up to 16 quantiles of a column."""
    edges = [np.unique(np.quantile(c, np.linspace(0, 1, 17)[1:-1])) for c in x.T]

    def grow(rows, slope, bend, left):
        value = slope[rows].sum() / (bend[rows].sum() + 1)
        best = (1e-6, None, None)
        if left:
            for c, cuts in enumerate(edges):
                for cut in cuts:
                    m = x[rows, c] <= cut
                    if leaf <= m.sum() <= len(rows) - leaf:
                        g, h = slope[rows][m], bend[rows][m]
                        G, H = slope[rows].sum(), bend[rows].sum()
                        gain = (g.sum() ** 2 / (h.sum() + 1) + (G - g.sum()) ** 2 / (H - h.sum() + 1)
                                - G ** 2 / (H + 1))
                        if gain > best[0]:
                            best = gain, c, cut
        if best[1] is None:
            return value
        m = x[rows, best[1]] <= best[2]
        return best[1], best[2], grow(rows[m], slope, bend, left - 1), grow(rows[~m], slope, bend, left - 1)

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
             "trees": (trees, (25, 50, 100))}


def loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def score(p, y):
    """Log loss, squared error, and the chance that a repeating world is ranked above another."""
    order = np.sort(p[y == 0])
    above = (np.searchsorted(order, p[y == 1], "left") + np.searchsorted(order, p[y == 1], "right")) / 2
    return dict(log_loss=loss(p, y), squared=float(((p - y) ** 2).mean()), ranked=float(above.mean() / len(order)))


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
