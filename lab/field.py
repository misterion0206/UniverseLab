"""Two-species reaction-diffusion on a 2D torus. Data-only specification plus one tick.

du/dt = Du L(u) - u v^2 + F (1 - u)
dv/dt = Dv L(v) + u v^2 - (F + k) v

L is the five-point Laplacian on unit spacing. The grid belongs to the world. Only time is
approximated: one tick is one time unit, split into `substeps` classical Runge-Kutta steps.
Repeating a run gives the same bytes on the same software. That says nothing about the
equation itself, so results count as tolerance grade and exact cycles are never claimed.
"""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from .engine import draws

ENGINE = "field-1"
FAMILY = "reaction-diffusion-2d"
UNIT = 1_000_000  # Parameters are whole millionths, so an identity never depends on printing.
DTYPES = {"float64": "<f8", "float32": "<f4"}
PARTS = ("diffusion_u", "diffusion_v", "feed", "kill")
STABLE = 2.7  # Below the real-axis stability limit 2.785 of the integrator.


@dataclass(frozen=True)
class FieldWorld:
    diffusion_u: int
    diffusion_v: int
    feed: int
    kill: int
    seed: int
    substeps: int = 1
    precision: str = "float64"
    shape_yx: tuple[int, int] = (64, 64)
    grain: int = 1

    def __post_init__(self):
        if any(type(getattr(self, name)) is not int or not 0 <= getattr(self, name) <= UNIT
               for name in PARTS):
            raise ValueError("Parameters are whole millionths from 0 to 1000000")
        if type(self.seed) is not int or not 1 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned nonzero 32-bit integer")
        if type(self.substeps) is not int or not 1 <= self.substeps <= 1024:
            raise ValueError("Invalid number of substeps")
        if type(self.precision) is not str or self.precision not in DTYPES:
            raise ValueError("Invalid precision")
        if (type(self.shape_yx) is not tuple or len(self.shape_yx) != 2
                or any(type(n) is not int or not 3 <= n <= 256 for n in self.shape_yx)):
            raise ValueError("Invalid field shape")
        if (type(self.grain) is not int or self.grain < 1
                or any(n % self.grain for n in self.shape_yx)):
            raise ValueError("The grain must divide both sides")
        # Diffusion alone must stay stable. The reaction terms are checked by step halving.
        if 8 * max(self.diffusion_u, self.diffusion_v) > STABLE * UNIT * self.substeps:
            raise ValueError("Time step is too large for this diffusion")

    def to_bytes(self):
        return json.dumps(dict(
            schema=1, engine=ENGINE, family=FAMILY, family_version=1,
            parameters_millionths={name: getattr(self, name) for name in PARTS},
            seed=self.seed, shape_yx=self.shape_yx, dtype=self.precision,
            encoding="species-u-v row-major little-endian ieee754", boundary="periodic",
            laplacian="five-point, unit spacing", integrator="classical runge-kutta 4",
            tick_time=1, substeps=self.substeps, update="synchronous",
            initialization=dict(generator="xorshift32",
                                shift_order=["left 13", "right 17", "left 5"],
                                order="blocks of u row-major, then of v, advance before use",
                                value="draw / 2^32", grain=self.grain),
        ), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

    @classmethod
    def from_bytes(cls, payload):
        """Accept canonical bytes only, so no unknown or altered field can pass."""
        document = json.loads(payload)
        try:
            world = cls(**document["parameters_millionths"], seed=document["seed"],
                        substeps=document["substeps"], precision=document["dtype"],
                        shape_yx=tuple(document["shape_yx"]),
                        grain=document["initialization"]["grain"])
        except (KeyError, TypeError) as error:
            raise ValueError("Incomplete field world") from error
        if world.to_bytes() != payload:
            raise ValueError("Unsupported or noncanonical field world")
        return world

    @property
    def world_id(self):
        return sha256(self.to_bytes()).hexdigest()

    @property
    def shape(self):
        return (2, *self.shape_yx)

    def initial(self):
        """Independent uniform noise in both species, one value per grain x grain block.

        Diffusion erases cell noise within a few ticks, so the grain sets how far apart the
        first differences are. No pattern is planted.
        """
        height, width = (n // self.grain for n in self.shape_yx)
        values = np.fromiter(draws(self.seed, 2 * height * width), dtype=np.uint32)
        blocks = (values / 2**32).astype(DTYPES[self.precision]).reshape(2, height, width)
        return blocks.repeat(self.grain, axis=1).repeat(self.grain, axis=2)


def rates(state, constants):
    diffusion, feed, loss = constants
    u, v = state
    # Rolls sum the four neighbours in one fixed order.
    around = np.roll(state, 1, 1) + np.roll(state, -1, 1) + np.roll(state, 1, 2) + np.roll(state, -1, 2)
    out = diffusion * (around - 4 * state)
    reaction = u * v * v
    out[0] += feed * (1 - u) - reaction
    out[1] += reaction - loss * v
    return out


def stepper(world):
    """Return the map from one tick to the next. All constants share the stored precision."""
    kind = np.dtype(DTYPES[world.precision]).type
    diffusion = np.array([world.diffusion_u, world.diffusion_v], dtype=np.float64) / UNIT
    constants = (diffusion.astype(kind).reshape(2, 1, 1), kind(world.feed / UNIT),
                 kind((world.feed + world.kill) / UNIT))
    h = kind(1 / world.substeps)
    half, sixth = kind(h / 2), kind(h / 6)

    def tick(state):
        for _ in range(world.substeps):
            a = rates(state, constants)
            b = rates(state + half * a, constants)
            c = rates(state + half * b, constants)
            d = rates(state + h * c, constants)
            state = state + sixth * (a + 2 * (b + c) + d)
        return state

    return tick


def valid(state):
    return bool(np.isfinite(state).all())
