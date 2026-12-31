"""Independent 3D reference. Imports nothing from lab.

It lists the 26 neighbours of every cell by index and gathers them, while the engine sums
shifted arrays. wrap=False builds a deliberately wrong open boundary for negative controls.
"""
from itertools import product

import numpy as np

OFFSETS = [d for d in product((-1, 0, 1), repeat=3) if any(d)]


def initial(seed, cutoff, shape):
    out = []
    for _ in range(shape[0] * shape[1] * shape[2]):
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        out.append(seed < cutoff)
    return np.array(out, dtype=np.uint8)


def neighbours(shape, wrap=True):
    """Row i holds the flat positions around cell i. The last position is always empty."""
    depth, height, width = shape
    empty = depth * height * width
    rows = []
    for z, y, x in product(range(depth), range(height), range(width)):
        row = []
        for dz, dy, dx in OFFSETS:
            k, j, i = z + dz, y + dy, x + dx
            if wrap:
                k, j, i = k % depth, j % height, i % width
            elif not (0 <= k < depth and 0 <= j < height and 0 <= i < width):
                row.append(empty)
                continue
            row.append((k * height + j) * width + i)
        rows.append(row)
    return np.array(rows, dtype=np.int64)


def advance(flat, around, born, survive):
    """born and survive are collections of neighbour counts."""
    counts = np.append(flat, 0)[around].sum(axis=1)
    return np.where(flat == 1, np.isin(counts, list(survive)),
                    np.isin(counts, list(born))).astype(np.uint8)


def scalar_advance(flat, shape, born, survive):
    """Literal cell-by-cell loop, for a few steps only."""
    depth, height, width = shape
    out = bytearray(len(flat))
    for z, y, x in product(range(depth), range(height), range(width)):
        n = sum(flat[(((z + dz) % depth) * height + (y + dy) % height) * width + (x + dx) % width]
                for dz, dy, dx in OFFSETS)
        here = (z * height + y) * width + x
        out[here] = n in (survive if flat[here] else born)
    return bytes(out)


def roll_advance(a, born, survive):
    """Third form, fast enough for whole trajectories: 26 shifted copies of a (z, y, x) array."""
    counts = np.zeros(a.shape, dtype=np.uint8)
    for offset in OFFSETS:
        counts += np.roll(a, offset, axis=(0, 1, 2))
    births, keeps = (np.isin(np.arange(27), list(part)) for part in (born, survive))
    return np.where(a == 1, keeps[counts], births[counts]).astype(np.uint8)
