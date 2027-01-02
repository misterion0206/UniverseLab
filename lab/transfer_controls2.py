"""Known inputs for lab/transfer2.py. Calibration only, never a discovery.

python -m lab.transfer_controls2 SEEDS_FROM COUNT     every condition of docs/descriptors/INFLUENCE-2.md as JSON
"""
import json
import sys
import time

import numpy as np

from . import batch
from .descriptor_controls import evolve, put, soup
from .transfer import track
from .transfer2 import STEPS, influence
from .transfer_controls import SHAPE, WAYS

LAST = STEPS + 4      # Four steps of lag must still leave enough states.


def records(rng, way):
    y, x = map(int, rng.integers(0, SHAPE[0], 2))
    across = np.arange(SHAPE[1])
    drift = np.cumsum(rng.normal(0, .15, LAST + 1))
    draw = lambda p: (rng.random(SHAPE) < p).astype(np.uint8)
    return dict(
        glider=evolve(put(np.zeros(SHAPE, np.uint8), WAYS[way], y, x), LAST),
        life=evolve(soup(rng, SHAPE), LAST),
        noise=np.stack([draw(.28) for _ in range(LAST + 1)]),
        flicker=np.stack([draw((.15, .45)[t % 2]) for t in range(LAST + 1)]),
        drift=np.stack([draw(.3 + .15 * np.sin(v)) for v in drift]),
        place=np.stack([draw(.3 + .2 * np.sin(2 * np.pi * across / SHAPE[1])) for _ in range(LAST + 1)]))


NOTHING = ("noise", "flicker", "drift", "place")    # Cells are drawn apart from each other.


def one(seed):
    rng = np.random.default_rng([seed, 245])
    way = list(WAYS)[seed % 4]
    a, back = records(rng, way), (-way[0], -way[1])
    path = track(a["glider"])["pieces"]
    short = lambda v: dict(excess=v["excess"], p=v["p"])
    return dict(
        seed=seed, way=way, pieces=len(path), life=path[0]["steps"], moved=path[0]["moved"],
        forward=short(influence(a["glider"], way, 4, seed=seed)), reverse=short(influence(a["glider"], back, 4, seed=seed)),
        near=short(influence(a["life"], (0, 1), 1, seed=seed)),
        # In one step nothing crosses nine cells, so any influence found there is false.
        far=short(influence(a["life"], (0, 9), 1, seed=seed)),
        nothing={n: short(influence(a[n], way, 1, seed=seed)) for n in NOTHING})


def judge(rows):
    empty = [v for r in rows for v in (*r["nothing"].values(), r["far"])]
    return {
        "1 glider followed exactly": all(r["pieces"] == 1 and r["life"] == LAST and [round(v) for v in r["moved"]]
                                         == [LAST // 4 * r["way"][0], LAST // 4 * r["way"][1]] for r in rows),
        "2 forward found, 10 times reverse": all(r["forward"]["p"] <= .01 and r["forward"]["excess"]
                                                 >= 10 * abs(r["reverse"]["excess"]) for r in rows),
        "3 neighbours in life found": all(r["near"]["p"] <= .01 and r["near"]["excess"] > .005 for r in rows),
        "4 no influence of 0.001 bit where none exists": all(abs(v["excess"]) < 1e-3 for v in empty),
        "5 at most 5 % of those pass p 0.01": sum(v["p"] <= .01 for v in empty) <= .05 * len(empty),
    }


if __name__ == "__main__":
    batch.lower_priority()
    start, count = map(int, sys.argv[1:3])
    rows = []
    for seed in range(start, start + count):
        while batch.pressure("."):
            time.sleep(5)
        rows.append(one(seed))
    print(json.dumps(dict(seeds=[start, start + count - 1], passed=judge(rows), rows=rows), indent=1))
