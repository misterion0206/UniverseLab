"""Binary counting worlds on a fixed network. Data-only specification plus one step.

A node sees how many of its neighbours are on, never which ones or where they are drawn.
Node numbers only name the entries of a state, and no layout exists here.
With memory=1 the rule result is combined (XOR) with the state one step earlier. That earlier
layer is hidden: it steers the next step but is not part of the visible pattern. The law can
then be run backwards, so every full state lies on a cycle. That is built in, not discovered.
"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import prod
import re

import numpy as np

from .engine import draws

ENGINE = "graph-1"
FAMILY = "binary-count-graph"
CUTOFF = 1_202_590_843  # Same start as the 2D worlds of engine 1.
COUNTS = 33             # A rule can name 0 to 32 neighbours. More than that is never listed.
TRIALS = 10             # Rewiring attempts per edge.
FORWARD = ((0, 1), (1, -1), (1, 0), (1, 1))  # Half of the eight neighbours of a grid cell.
TOPOLOGIES = {
    "lattice": "torus of rows x columns, eight neighbours, edges by node then "
               "right, down-left, down, down-right",
    "rewired": "lattice, then 10 trials per edge: draw edges i and j and a node bit, swap ends "
               "(a,b)(c,d) to (a,d)(c,b), with c,d exchanged first when the bit is 1. A trial "
               "that would make a loop or a double edge is skipped",
    "random": "4 x nodes distinct edges, drawn as pairs of nodes, loops and repeats redrawn",
}
PICKS = "xorshift32, highest bits, values beyond the range redrawn"


@lru_cache(maxsize=256)
def table(rule):
    """Same writing as the 3D rules, with its own prefix: G:B3/S2,3."""
    match = re.fullmatch(r"G:B([0-9,]*)/S([0-9,]*)", rule)
    if not match:
        raise ValueError("Expected a graph rule such as G:B3/S2,3")
    parts = []
    for text, first in zip(match.groups(), (1, 0)):
        counts = [int(n) for n in text.split(",") if n]
        if (",".join(map(str, counts)) != text or counts != sorted(set(counts))
                or any(not first <= n < COUNTS for n in counts)):
            raise ValueError("Expected a canonical graph rule, without B0")
        parts.append(counts)
    return np.frombuffer(bytes(n in part for part in parts for n in range(COUNTS)),
                         dtype=np.uint8).reshape(2, COUNTS)


def picker(seed):
    """Unbiased draws below a size, from one stream."""
    stream = draws(seed, 2**63)

    def pick(size):
        shift = 32 - (size - 1).bit_length()
        while True:
            value = next(stream) >> shift
            if value < size:
                return value

    return pick


@lru_cache(maxsize=64)
def edges(topology, sizes, seed):
    """Undirected edges as pairs of node numbers. No loops and no double edges."""
    nodes = prod(sizes)
    if topology == "random":
        pick, chosen = picker(seed), {}
        while len(chosen) < 4 * nodes:
            a, b = pick(nodes), pick(nodes)
            if a != b:
                chosen[min(a, b), max(a, b)] = None
        return tuple(chosen)
    rows, columns = sizes
    out = [(y * columns + x, (y + dy) % rows * columns + (x + dx) % columns)
           for y in range(rows) for x in range(columns) for dy, dx in FORWARD]
    if topology == "rewired":
        pick, present = picker(seed), {frozenset(e) for e in out}
        for _ in range(TRIALS * len(out)):
            i, j, flip = pick(len(out)), pick(len(out)), pick(2)
            (a, b), (c, d) = out[i], out[j][::-1] if flip else out[j]
            new = frozenset((a, d)), frozenset((c, b))
            # Two edges that share a node give a loop, or give the same pair back.
            if i == j or a == d or c == b or new[0] in present or new[1] in present:
                continue
            present -= {frozenset(out[i]), frozenset(out[j])}
            present |= set(new)
            out[i], out[j] = (a, d), (c, b)
    return tuple(out)


@dataclass(frozen=True)
class GraphWorld:
    rule: str
    seed: int
    topology: str = "lattice"
    sizes: tuple[int, ...] = (16, 16)  # Rows and columns, or the number of nodes if random.
    topology_seed: int | None = None
    memory: int = 0
    cutoff: int = CUTOFF

    def __post_init__(self):
        if type(self.rule) is not str:
            raise ValueError("Expected a graph rule string")
        table(self.rule)
        if type(self.topology) is not str or self.topology not in TOPOLOGIES:
            raise ValueError("Unknown topology")
        seeds = [self.seed] + ([] if self.topology == "lattice" else [self.topology_seed])
        if any(type(n) is not int or not 1 <= n < 2**32 for n in seeds):
            raise ValueError("Seeds must be unsigned nonzero 32-bit integers")
        if self.topology == "lattice" and self.topology_seed is not None:
            raise ValueError("A lattice has no topology seed")
        random = self.topology == "random"
        if (type(self.sizes) is not tuple or len(self.sizes) != (1 if random else 2)
                or any(type(n) is not int or n < (16 if random else 4) for n in self.sizes)
                or prod(self.sizes) > 16384):
            raise ValueError("Invalid graph size")
        if type(self.memory) is not int or self.memory not in (0, 1):
            raise ValueError("Memory is 0 or 1 earlier layers")
        if type(self.cutoff) is not int or not 0 <= self.cutoff <= 2**32:
            raise ValueError("Invalid density cutoff")

    def to_bytes(self):
        return json.dumps(dict(
            schema=1, engine=ENGINE, family=FAMILY, family_version=1, rule=self.rule,
            seed=self.seed, dtype="uint8", encoding="layers by node number, uint8",
            topology=dict(kind=self.topology, sizes=self.sizes, seed=self.topology_seed,
                          construction=TOPOLOGIES[self.topology], picks=PICKS),
            neighborhood="nodes joined by an edge, self excluded", update="synchronous",
            step_ticks=1, memory=self.memory,
            hidden="one earlier layer, combined with the rule result by xor" if self.memory else None,
            initialization=dict(generator="xorshift32",
                                shift_order=["left 13", "right 17", "left 5"],
                                order="visible layer, then earlier layer, advance before comparison",
                                on_if_below=self.cutoff),
        ), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

    @classmethod
    def from_bytes(cls, payload):
        """Accept canonical bytes only, so no unknown or altered field can pass."""
        document = json.loads(payload)
        try:
            shape = document["topology"]
            world = cls(document["rule"], document["seed"], shape["kind"], tuple(shape["sizes"]),
                        shape["seed"], document["memory"],
                        document["initialization"]["on_if_below"])
        except (KeyError, TypeError) as error:
            raise ValueError("Incomplete graph world") from error
        if world.to_bytes() != payload:
            raise ValueError("Unsupported or noncanonical graph world")
        return world

    @property
    def world_id(self):
        return sha256(self.to_bytes()).hexdigest()

    @property
    def shape(self):
        return 1 + self.memory, prod(self.sizes)

    def initial(self):
        values = np.fromiter(draws(self.seed, prod(self.shape)), dtype=np.uint32)
        return (values < self.cutoff).astype(np.uint8).reshape(self.shape)

    def edges(self):
        return edges(self.topology, self.sizes, self.topology_seed)


def stepper(links, nodes, rule, memory):
    """Map one full state to the next. Takes any edge list, so nodes can be renumbered."""
    around = [[] for _ in range(nodes)]
    for a, b in links:
        around[a].append(b)
        around[b].append(a)
    width = max(map(len, around))
    # Short rows point at one extra node that is always off.
    index = np.array([row + [nodes] * (width - len(row)) for row in around], dtype=np.int64)
    lut = np.zeros((2, max(COUNTS, width + 1)), dtype=np.uint8)
    lut[:, :COUNTS] = table(rule)

    def step(state):
        now = state[0]
        counts = np.append(now, np.uint8(0))[index].sum(axis=1, dtype=np.int64)
        new = lut[now, counts]
        return np.stack((new ^ state[1], now)) if memory else new[None]

    return step
