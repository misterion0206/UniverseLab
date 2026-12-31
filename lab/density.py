"""Versioned density-only extension; legacy engine remains unchanged."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np

from .engine import H, W, World, draws, grid_step, table
from .world_spec import WorldSpec

LEGACY_CUTOFF = 1202590843


@dataclass(frozen=True)
class DensityWorld:
    rule: str
    seed: int
    cutoff: int = LEGACY_CUTOFF

    def __post_init__(self):
        if World(self.rule, self.seed).kind != "grid":
            raise ValueError("Expected binary 2D rule")
        if type(self.cutoff) is not int or not 0 <= self.cutoff <= 2**32:
            raise ValueError("Invalid density cutoff")

    def to_bytes(self):
        """Schema 2 changes on_if_below only. A v1 world keeps its v1 identity."""
        legacy = WorldSpec(self.rule, self.seed)
        legacy.to_world()  # Refuse if the active engine is no longer v1.
        if self.cutoff == LEGACY_CUTOFF:
            return legacy.to_bytes()
        document = asdict(legacy)
        document["schema"] = 2
        document["initialization"]["on_if_below"] = self.cutoff
        return json.dumps(document, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")

    @classmethod
    def from_bytes(cls, payload):
        """Accept canonical bytes only, so no unknown or altered field can pass."""
        document = json.loads(payload)
        try:
            world = cls(document["rule"], document["seed"],
                        document["initialization"]["on_if_below"])
        except (KeyError, TypeError) as error:
            raise ValueError("Incomplete density world") from error
        if world.to_bytes() != payload:
            raise ValueError("Unsupported or noncanonical density world")
        return world

    @property
    def world_id(self):
        return sha256(self.to_bytes()).hexdigest()

    def initial(self):
        values = np.fromiter(draws(self.seed, H * W), dtype=np.uint32).reshape(H, W)
        return (values < self.cutoff).astype(np.uint8)

    def replay(self, steps):
        if type(steps) is not int or steps < 0:
            raise ValueError("Invalid step count")
        a = self.initial()
        yield a
        lut = table(self.rule)
        for _ in range(steps):
            a = grid_step(a, lut)
            yield a
