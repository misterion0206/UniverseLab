"""Immutable, data-only specifications. No I/O, timers, UI or model calls."""
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np

VERSION = "1"
W, H, END = 128, 72, 256
VOLUME = "3D B5/S45"
FIELD = "Field dt=0.1"
GRAPH = "Graph B2/S12"


@dataclass(frozen=True)
class World:
    rule: str
    seed: int

    def __post_init__(self):
        if type(self.seed) is not int or not 1 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned nonzero 32-bit integer")
        if self.rule not in (VOLUME, FIELD, GRAPH):
            table(self.rule)

    @property
    def kind(self):
        return {VOLUME: "volume", FIELD: "field", GRAPH: "graph"}.get(self.rule, "grid")


@lru_cache(maxsize=256)
def table(rule):
    match = re.fullmatch(r"B([1-8]{0,8})/S([0-8]{0,9})", rule)
    if not match or any("".join(sorted(set(x))) != x for x in match.groups()):
        raise ValueError("Expected canonical B/S counts, without B0")
    lut = np.array([[str(i) in part for i in range(9)] for part in match.groups()],
                   dtype=np.uint8)
    lut.flags.writeable = False
    return lut


def draws(seed, count):
    for _ in range(count):
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        yield seed


def initial(spec):
    shape = {"volume": (20, 20, 20), "graph": (96,)}.get(spec.kind, (H, W))
    values = np.fromiter(draws(spec.seed, int(np.prod(shape))), dtype=np.uint32).reshape(shape)
    if spec.kind == "field":
        return values.astype(np.float64) / 2**32
    cutoff = 600_000_000 if spec.kind == "volume" else 1202590843
    return (values < cutoff).astype(np.uint8)


def graph(seed):
    # Independent fixed topology; layout coordinates never enter the update.
    x = np.fromiter(draws(seed ^ 0x13579BD or 1, 96 * 96), dtype=np.uint32)
    upper = np.triu(x.reshape(96, 96) < 235_000_000, k=1)
    return (upper | upper.T).astype(np.uint8)


def graph_step(a, adj):
    n = adj @ a
    return ((n == 2) | ((n == 1) & (a == 1))).astype(np.uint8)


def box(a, dims):
    result = a
    for axis in range(-1, -1 - dims, -1):
        result = result + np.roll(result, 1, axis) + np.roll(result, -1, axis)
    return result


def grid_step(a, lut):
    # Leading batch dimensions never take part in the neighbourhood.
    return lut[a, box(a, 2) - a]


def field_step(a, dt=0.1):
    mean = (box(a, 2) - a) / 8
    growth = 2 * np.exp(-((mean - 0.36) / 0.15) ** 2) - 1
    return np.clip(a + dt * growth, 0, 1)


def stepper(spec):
    if spec.kind == "grid":
        lut = table(spec.rule)
        return lambda a: grid_step(a, lut)
    if spec.kind == "volume":
        def volume(a):
            n = box(a, 3) - a
            return ((n == 5) | ((n == 4) & (a == 1))).astype(np.uint8)
        return volume
    if spec.kind == "graph":
        adj = graph(spec.seed)
        return lambda a: graph_step(a, adj)
    return field_step


def replay(spec, end=END):
    a = initial(spec)
    advance = stepper(spec)
    yield a
    for _ in range(end):
        a = advance(a)
        yield a
