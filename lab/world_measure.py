"""Describe a world, never a picture.

Two versions of a detector that took any stack of 0/1 pictures were refuted: density waves and
resized pictures made without any interaction still looked structured. Nothing in the pixels tells
them apart. Here the input is the specification of a world whose law, torus and history are known,
and the states are computed here. Pictures, open borders and outside recordings cannot enter.
"""
from dataclasses import dataclass

import numpy as np

from . import worlds
from .density import DensityWorld
from .descriptors2 import ALPHA, DRAWS, GAIN, NUMBERS, ORDER, agreement, clumping, gain, returned, surrogates
from .world_spec import WorldSpec

START, STEPS = 128, 64     # Skip the first fading of the random start, then watch this many steps.
ALLOWED = (WorldSpec, DensityWorld)   # Deterministic 2D laws on a torus, 72 x 128 cells.


@dataclass(frozen=True)
class Record:
    """States of one world. Made by record() only."""
    world_id: str
    start: int
    states: np.ndarray


def record(spec, start=START, steps=STEPS):
    if type(spec) not in ALLOWED:
        raise TypeError("Only the specification of a known 2D torus world can be measured, not pictures")
    law, kept = worlds.law(spec), []
    for t, state in enumerate(worlds.replay(law, start + steps)):
        if t >= start:
            kept.append(state)
    return Record(spec.world_id, start, np.stack(kept))


def scrambled(kept, seed):
    """The same world, every cell drawn at another place. Its law still holds, its space is gone."""
    a = kept.states
    order = np.random.default_rng([seed, 244]).permutation(a[0].size)
    return Record(kept.world_id, kept.start, a.reshape(len(a), -1)[:, order].reshape(a.shape))


def describe(kept, seed=0):
    """Numbers and one label: static, periodic, moving, structured, unordered or unknown."""
    if type(kept) is not Record:
        raise TypeError("Use record(spec)")
    a = kept.states
    mine = np.array([agreement(a), clumping(a), gain(a)])
    out = dict(world_id=kept.world_id, start=kept.start, steps=len(a) - 1, density=float(a[-1].mean()),
               activity=float((a[1:] != a[:-1]).mean()), **dict(zip(NUMBERS[2:], map(float, mine))),
               returned=returned(a, True), beyond=None)
    if out["returned"]:                     # A fact of a deterministic world, not a judgement.
        _, period, shift = out["returned"]
        out["label"] = "moving" if shift != (0, 0) else "static" if period == 1 else "periodic"
        return out
    free = np.array([(agreement(s), clumping(s), gain(s)) for s in surrogates(a, np.random.default_rng(seed))])
    high, low = ((1 + side.sum(0)) / (DRAWS + 1) for side in (free >= mine, free <= mine))
    beyond = mine - free.mean(0)
    ordered = any(min(high[i], low[i]) <= ALPHA and abs(beyond[i]) >= ORDER[i] for i in (0, 1))
    linked = high[2] <= ALPHA and beyond[2] >= GAIN
    out["beyond"] = [float(v) for v in beyond]
    out["label"] = "structured" if ordered and linked else "unknown" if ordered or linked else "unordered"
    return out
