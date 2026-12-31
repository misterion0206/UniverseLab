"""Binary outer-totalistic worlds on a 3D torus. Data-only specification plus one step."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import re

import numpy as np

from .engine import box, draws

ENGINE = "volume-1"
FAMILY = "binary-outer-totalistic-3d"
LEGACY_CUTOFF = 600_000_000  # Same start as the "3D B5/S45" display case of engine 1.
COUNTS = 27


@lru_cache(maxsize=256)
def table(rule):
    """Counts reach 26, so they are ascending decimal lists: 3D:B5/S4,5.

    The prefix is required. Without it the 2D rule B3/S23 would also be a valid 3D rule
    that survives on 23 neighbours.
    """
    match = re.fullmatch(r"3D:B([0-9,]*)/S([0-9,]*)", rule)
    if not match:
        raise ValueError("Expected a 3D rule such as 3D:B5/S4,5")
    parts = []
    for text, first in zip(match.groups(), (1, 0)):
        counts = [int(n) for n in text.split(",") if n]
        if (",".join(map(str, counts)) != text or counts != sorted(set(counts))
                or any(not first <= n < COUNTS for n in counts)):
            raise ValueError("Expected a canonical 3D rule, without B0")
        parts.append(counts)
    # Shared through the cache, so it sits on immutable bytes.
    return np.frombuffer(bytes(n in part for part in parts for n in range(COUNTS)),
                         dtype=np.uint8).reshape(2, COUNTS)


@dataclass(frozen=True)
class VolumeWorld:
    rule: str
    seed: int
    cutoff: int = LEGACY_CUTOFF
    shape_zyx: tuple[int, int, int] = (20, 20, 20)

    def __post_init__(self):
        if type(self.rule) is not str:
            raise ValueError("Expected a 3D rule string")
        table(self.rule)
        if type(self.seed) is not int or not 1 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned nonzero 32-bit integer")
        if type(self.cutoff) is not int or not 0 <= self.cutoff <= 2**32:
            raise ValueError("Invalid density cutoff")
        # Below 3 cells a periodic neighbourhood would count the same cell twice.
        if (type(self.shape_zyx) is not tuple or len(self.shape_zyx) != 3
                or any(type(n) is not int or not 3 <= n <= 128 for n in self.shape_zyx)):
            raise ValueError("Invalid 3D shape")

    def to_bytes(self):
        return json.dumps(dict(
            schema=1, engine=ENGINE, family=FAMILY, family_version=1, rule=self.rule,
            seed=self.seed, shape_zyx=self.shape_zyx, dtype="uint8",
            encoding="row-major-uint8", boundary="periodic",
            neighborhood="Moore radius 1, center excluded", update="synchronous", step_ticks=1,
            initialization=dict(generator="xorshift32",
                                shift_order=["left 13", "right 17", "left 5"],
                                order="row-major, advance before comparison",
                                on_if_below=self.cutoff),
        ), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

    @classmethod
    def from_bytes(cls, payload):
        """Accept canonical bytes only, so no unknown or altered field can pass."""
        document = json.loads(payload)
        try:
            world = cls(document["rule"], document["seed"],
                        document["initialization"]["on_if_below"], tuple(document["shape_zyx"]))
        except (KeyError, TypeError) as error:
            raise ValueError("Incomplete 3D world") from error
        if world.to_bytes() != payload:
            raise ValueError("Unsupported or noncanonical 3D world")
        return world

    @property
    def world_id(self):
        return sha256(self.to_bytes()).hexdigest()

    def initial(self):
        size = int(np.prod(self.shape_zyx))
        values = np.fromiter(draws(self.seed, size), dtype=np.uint32)
        return (values < self.cutoff).astype(np.uint8).reshape(self.shape_zyx)


def step(a, lut):
    # At most 27 cells are summed, so uint8 cannot overflow.
    return lut[a, box(a, 3) - a]
