"""Known inputs for tracking and influence. Calibration only, never a discovery.

python -m lab.transfer_controls SEEDS_FROM COUNT     every condition of docs/descriptors/INFLUENCE.md as JSON
"""
import json
import sys
import time

import numpy as np

from . import batch
from .descriptor_controls import GLIDER, evolve, put, soup
from .transfer import influence, information, track

SHAPE, STEPS = (48, 48), 60
WAYS = {(1, 1): GLIDER, (1, -1): GLIDER[:, ::-1], (-1, 1): GLIDER[::-1], (-1, -1): GLIDER[::-1, ::-1]}


def glider(rng, way):
    y, x = rng.integers(0, SHAPE[0], 2)
    return evolve(put(np.zeros(SHAPE, np.uint8), WAYS[way], int(y), int(x)), STEPS)


def driven(rng, blur=0.0):
    """x repeats a hidden signal after one step and y after two. Nothing ever passes from x to y."""
    z = (rng.random((200, 40, 40)) < .5).astype(np.uint8)
    x, y, seen = z[1:-1], z[:-2], z[2:-2]
    seen = np.where(rng.random(seen.shape) < blur, 1 - seen, seen)
    return y[2:], x[1:-1], y[1:-1], seen


def one(seed):
    rng = np.random.default_rng([seed, 45])
    way = list(WAYS)[seed % 4]
    a, back = glider(rng, way), (-way[0], -way[1])
    path = track(a)
    forward, reverse = influence(a, way, 4, seed=seed), influence(a, back, 4, seed=seed)
    mixed = influence(a[rng.permutation(len(a))], way, 4, seed=seed)
    noise = np.stack([soup(rng, SHAPE) for _ in range(STEPS)])
    sparse = np.stack([soup(rng, SHAPE, .03) for _ in range(STEPS)])
    target, source, own, driver = driven(rng)
    blurred = driven(np.random.default_rng([seed, 46]), .1)
    alone = influence(noise, way, 4, seed=seed)
    return dict(
        seed=seed, way=way,
        pieces=len(path["pieces"]), life=path["pieces"][0]["steps"], moved=path["pieces"][0]["moved"],
        forward=forward["excess"], forward_p=forward["p"], reverse=reverse["excess"], scrambled=mixed["excess"],
        noise=alone["excess"], noise_p=alone["p"], noise_life=track(sparse)["pieces"][0]["steps"],
        driver_hidden=information(target, source, own), driver_given=information(target, source, own, driver),
        driver_blurred=information(*blurred),
        one_step_forward=influence(a, way, 1, seed=seed)["excess"],
        one_step_reverse=influence(a, back, 1, seed=seed)["excess"])


def judge(rows):
    quarter = STEPS // 4
    return {
        "1 glider followed exactly": all(r["pieces"] == 1 and r["life"] == STEPS and list(r["moved"]) ==
                                         [quarter * r["way"][0], quarter * r["way"][1]] for r in rows),
        "2 forward at least 10 times reverse": all(r["forward_p"] <= .01 and r["forward"] >= 10 * abs(r["reverse"])
                                                  for r in rows),
        "3 scrambled time loses 80 %": all(r["scrambled"] <= .2 * r["forward"] for r in rows),
        "4 noise carries nothing": all(abs(r["noise"]) < 1e-3 for r in rows)
                                   and sum(r["noise_p"] <= .01 for r in rows) <= max(1, len(rows) // 10),
        "5 noise leaves no lasting piece": all(r["noise_life"] < STEPS / 2 for r in rows),
        "6 a seen common driver explains all": all(r["driver_hidden"] > .5 and abs(r["driver_given"]) < 1e-3
                                                   for r in rows),
    }


def main(start, count):
    rows = []
    for seed in range(start, start + count):
        while batch.pressure("."):
            time.sleep(5)
        rows.append(one(seed))
    return dict(seeds=[start, start + count - 1], passed=judge(rows),
                known_failures=dict(
                    one_step_points_backwards=sum(r["one_step_reverse"] > r["one_step_forward"] for r in rows),
                    blurred_driver_still_looks_like_influence=sum(r["driver_blurred"] > .01 for r in rows)),
                rows=rows)


if __name__ == "__main__":
    batch.lower_priority()
    print(json.dumps(main(*map(int, sys.argv[1:3])), indent=1))
