"""How much of a field result comes from the equation, the time step and the precision.

python -m lab.field_calibration broad|stress SHARD     (shards can run side by side)
broad: random parameter sets, short runs, observed order and independent reference.
stress: published settings that keep changing for long, to show when trajectories separate.
Neither may enter a formal panel, and the stress settings are no discovery of this project.
"""
import json
from math import log2
from random import Random
import sys

import numpy as np

from . import batch
from .field import FieldWorld, UNIT, stepper
from reference import field_reference as ref

START, SETS, SHARDS, GRAIN = 2026123120, 24, 4, 8
SHAPE, END, EARLY = (48, 48), 256, 4
SUBSTEPS = (1, 2, 4, 8, 16)
CHOSEN = 4          # Substeps meant for formal work.
SPLIT = 1e-3        # Largest cell difference that still counts as the same trajectory.
STRESS = ((26_000, 51_000, 3), (26_000, 51_000, 5), (14_000, 39_000, 3), (14_000, 39_000, 5),
          (18_000, 45_000, 3), (22_000, 51_000, 3))
STRESS_END = 8192
RANGES = ((20_000, 250_000), (20_000, 250_000), (0, 100_000), (0, 100_000))


def sets():
    rng = Random(START)
    return [([rng.randrange(low, high + 1) for low, high in RANGES], rng.randrange(1, 2**32))
            for _ in range(SETS)]


def gap(a, b):
    return float(np.abs(a.astype(np.float64) - b).max())


def order(errors):
    """Observed order between the two finest pairs above rounding noise, or None."""
    pairs = [(a, b) for a, b in zip(errors, errors[1:]) if b > 1e-12]
    return log2(pairs[-1][0] / pairs[-1][1]) if pairs else None


def study(parameters, seed):
    worlds = [FieldWorld(*parameters, seed, n, shape_yx=SHAPE, grain=GRAIN) for n in SUBSTEPS]
    single = FieldWorld(*parameters, seed, CHOSEN, "float32", SHAPE, GRAIN)
    states, steps = [w.initial() for w in worlds], [stepper(w) for w in worlds]
    low, low_step = single.initial(), stepper(single)
    tables = [ref.neighbours(SHAPE, wrap) for wrap in (True, False)]
    others = [ref.initial(seed, SHAPE, GRAIN) for _ in tables]
    real = [p / UNIT for p in parameters]
    early, worst, split, precision, independent, border = None, 0.0, None, 0.0, 0.0, 0.0
    for tick in range(1, END + 1):
        states = [step(s) for step, s in zip(steps, states)]
        low = low_step(low)
        chosen = states[SUBSTEPS.index(CHOSEN)]
        errors = [gap(a, b) for a, b in zip(states, states[1:])]
        worst = max(worst, gap(chosen, states[-1]))
        apart = gap(low, chosen)
        precision = max(precision, apart)
        if split is None and apart > SPLIT:
            split = tick
        if tick <= 16:
            others = [ref.advance(o, t, real, 8) for o, t in zip(others, tables)]
            independent = max(independent, gap(others[0].reshape(chosen.shape), states[-1]))
            border = max(border, gap(others[1].reshape(chosen.shape), states[-1]))
        if tick == EARLY:
            early = errors
    return dict(parameters=parameters, seed=seed, early_halving_errors=early, order=order(early),
                final_halving_errors=errors, chosen_worst_error=worst, float32_worst_gap=precision,
                float32_split_tick=split, reference_gap_16=independent, wrong_border_gap_16=border,
                final_spread=[float(part.std()) for part in states[-1]])


def stress(feed, kill, seed):
    """First tick at which float32, or a halved step, leaves the chosen float64 run."""
    def make(substeps, precision="float64"):
        world = FieldWorld(160_000, 80_000, feed, kill, seed, substeps, precision, (64, 64), 16)
        return world.initial(), stepper(world)

    (state, step), *others = make(CHOSEN), make(CHOSEN, "float32"), make(2 * CHOSEN)
    names, splits = ("float32", "half_step"), {}
    others, samples = dict(zip(names, others)), []
    for tick in range(1, STRESS_END + 1):
        before, state = state, step(state)
        apart = {}
        for name in names:
            others[name] = others[name][1](others[name][0]), others[name][1]
            apart[name] = gap(others[name][0], state)
            if apart[name] > SPLIT:
                splits.setdefault(name, tick)
        if tick % 1024 == 0:
            samples.append(dict(tick=tick, **apart, spread_v=float(state[1].std()),
                                last_change=gap(state, before)))
    return dict(feed=feed, kill=kill, seed=seed, split_tick={n: splits.get(n) for n in names},
                samples=samples)


if __name__ == "__main__":
    batch.lower_priority()
    part, shard = sys.argv[1], int(sys.argv[2])
    if part == "broad":
        rows = [study(*s) for i, s in enumerate(sets()) if i % SHARDS == shard]
    elif part == "stress":
        rows = [stress(*STRESS[shard])]
    else:
        raise SystemExit(__doc__)
    print(json.dumps(rows, indent=1))
