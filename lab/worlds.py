"""One execution interface for every world family. Specifications stay pure data.

Planning, checkpoints, retention and replay use only load, law and replay. A new family adds
its own module and one FAMILIES entry. It never edits the law of another family.
"""
from collections.abc import Callable
from dataclasses import dataclass
import json
from math import prod

import numpy as np

from . import engine, field, graph, volume
from .density import DensityWorld
from .field import FieldWorld
from .graph import GraphWorld
from .volume import VolumeWorld
from .world_spec import WorldSpec

GRID = "binary-outer-totalistic-2d"


@dataclass(frozen=True)
class Law:
    """Executable view of one immutable specification."""
    spec: object
    shape: tuple[int, ...]
    dtype: str      # Explicit byte order, for example |u1 or <f8.
    encoding: str
    grade: str      # bitwise, tolerance or statistical. See docs/METHODS.md.
    initial: Callable
    step: Callable
    valid: Callable   # Whether decoded values belong to the family.
    active: Callable  # Count of active cells, or None where that has no meaning.

    @property
    def size(self):
        return prod(self.shape) * np.dtype(self.dtype).itemsize

    def encode(self, state):
        if state.dtype.str != self.dtype or state.shape != self.shape:
            raise ValueError("State does not match its family")
        if not self.valid(state):
            raise ValueError("State outside its family's domain")
        return state.tobytes()

    def decode(self, raw):
        if len(raw) != self.size:
            raise ValueError("Wrong state size")
        state = np.frombuffer(raw, dtype=self.dtype).reshape(self.shape)
        if not self.valid(state):
            raise ValueError("State outside its family's domain")
        return state


def _binary(spec, shape, initial, step):
    return Law(spec, shape, "|u1", "row-major-uint8", "bitwise", initial, step,
               valid=lambda a: bool((a <= 1).all()), active=lambda a: int(a.sum()))


def _grid(spec):
    world = spec.to_world()
    return _binary(spec, spec.shape_yx, lambda: engine.initial(world), engine.stepper(world))


def _density(spec):
    lut = engine.table(spec.rule)
    return _binary(spec, (engine.H, engine.W), spec.initial, lambda a: engine.grid_step(a, lut))


def _volume(spec):
    lut = volume.table(spec.rule)
    return _binary(spec, spec.shape_zyx, spec.initial, lambda a: volume.step(a, lut))


def _field(spec):
    # Raw floating-point values are the state. A rounded picture never stands in for them.
    return Law(spec, spec.shape, field.DTYPES[spec.precision], "species-row-major-ieee754",
               "tolerance", spec.initial, field.stepper(spec), valid=field.valid,
               active=lambda a: None)


def _graph(spec):
    # The hidden earlier layer belongs to the state. Only the visible one counts as active.
    step = graph.stepper(spec.edges(), spec.shape[1], spec.rule, spec.memory)
    return Law(spec, spec.shape, "|u1", "layers-by-node-uint8", "bitwise", spec.initial, step,
               valid=lambda a: bool((a <= 1).all()), active=lambda a: int(a[0].sum()))


# (family, schema) of the stored document -> specification type and builder.
FAMILIES = {
    (GRID, 1): (WorldSpec, _grid),
    (GRID, 2): (DensityWorld, _density),
    (volume.FAMILY, 1): (VolumeWorld, _volume),
    (field.FAMILY, 1): (FieldWorld, _field),
    (graph.FAMILY, 1): (GraphWorld, _graph),
}


def _proposed_graph(data, seed, network):
    kind = data["topology"]
    return GraphWorld(data["rule"], seed, kind, (256,) if kind == "random" else (16, 16),
                      None if kind == "lattice" else network)


# What a researcher may propose, and how the host completes it. The host alone draws the seed of
# the start and of the network. Starts, sizes, diffusion and time step stay as written here.
PROPOSABLE = {
    GRID: (("rule",), lambda data, seed, network: WorldSpec(data["rule"], seed)),
    volume.FAMILY: (("rule",), lambda data, seed, network: VolumeWorld(data["rule"], seed)),
    field.FAMILY: (("feed", "kill"), lambda data, seed, network: FieldWorld(
        160_000, 80_000, data["feed"], data["kill"], seed, 4, shape_yx=(48, 48), grain=4)),
    graph.FAMILY: (("rule", "topology"), _proposed_graph),
}


def load(payload):
    """Restore a specification. Unknown families never fall back to a current default."""
    try:
        document = json.loads(payload)
        key = document["family"], document["schema"]
        kind = FAMILIES.get(key)
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        raise ValueError("Unreadable world specification") from error
    if kind is None:
        raise ValueError(f"Unsupported world family or schema: {key!r}")
    return kind[0].from_bytes(payload)


def law(spec):
    for kind, build in FAMILIES.values():
        if type(spec) is kind:
            return build(spec)
    raise ValueError(f"No law for {type(spec).__name__}")


def replay(law, end):
    """Every state from birth to end, inclusive.

    The observer gets a copy over immutable bytes, so nothing it does can steer the world.
    """
    state = law.initial()
    yield _copy(state)
    for _ in range(end):
        state = law.step(state)
        yield _copy(state)


def _copy(state):
    return np.frombuffer(state.tobytes(), dtype=state.dtype).reshape(state.shape)
