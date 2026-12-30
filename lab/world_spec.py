"""Read-only expansion of legacy binary 2D worlds. No observation or run state."""
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json

from . import engine as runtime


# Keep the v1 contract pinned even if the active engine changes later.
_V1 = "1"


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    """Reject duplicate JSON keys before the decoder discards earlier values."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate world field: {key}")
        result[key] = value
    return result


def _check_v1(actual: object, expected: object, path: str = "world") -> None:
    """Match every field of the expanded law, including exact JSON types."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in expected:
            if key not in actual:
                raise ValueError(f"Missing {path}.{key}")
            _check_v1(actual[key], expected[key], f"{path}.{key}")
        for key in actual:
            if key not in expected:
                raise ValueError(f"Unknown {path}.{key}")
        return
    # Frozen tuples are arrays on the wire. Check each element's type too.
    if isinstance(expected, tuple) and isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f"Invalid length for {path}")
        for i, (value, reference) in enumerate(zip(actual, expected, strict=True)):
            _check_v1(value, reference, f"{path}[{i}]")
        return
    # Python otherwise considers True, 1 and 1.0 equal.
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"Unsupported value for {path}")


@dataclass(frozen=True, slots=True)
class _InitializationV1:
    generator: str = "xorshift32"
    shift_order: tuple[str, ...] = ("left 13", "right 17", "left 5")
    order: str = "row-major, advance before comparison"
    on_if_below: int = 1202590843


@dataclass(frozen=True, slots=True)
class WorldSpec:
    """Complete v1 grid law. Only the rule and seed vary between legacy worlds."""

    rule: str
    seed: int
    schema: int = field(init=False, default=1)
    engine: str = field(init=False, default=_V1)
    family: str = field(init=False, default="binary-outer-totalistic-2d")
    family_version: int = field(init=False, default=1)
    shape_yx: tuple[int, int] = field(init=False, default=(72, 128))
    dtype: str = field(init=False, default="uint8")
    encoding: str = field(init=False, default="row-major-uint8")
    boundary: str = field(init=False, default="periodic")
    neighborhood: str = field(init=False, default="Moore radius 1, center excluded")
    update: str = field(init=False, default="synchronous")
    step_ticks: int = field(init=False, default=1)
    initialization: _InitializationV1 = field(init=False, default=_InitializationV1())

    def __post_init__(self) -> None:
        if type(self.rule) is not str:
            raise ValueError("Expected a v1 grid rule string")
        # Reuse the original seed bounds and rule parser, including empty B/S.
        if runtime.World(self.rule, self.seed).kind != "grid":
            raise ValueError("Expected a v1 binary 2D grid rule")

    @classmethod
    def from_legacy(cls, rule: str, seed: int, *, engine_version: str = _V1) -> "WorldSpec":
        if type(engine_version) is not str or engine_version != _V1:
            raise ValueError(f"Unsupported legacy engine version: {engine_version!r}")
        return cls(rule=rule, seed=seed)

    def to_world(self) -> runtime.World:
        """Resolve only if the installed engine still implements the v1 grid."""
        if runtime.VERSION != self.engine or (runtime.H, runtime.W) != self.shape_yx:
            raise ValueError("Active engine cannot replay this v1 grid")
        return runtime.World(self.rule, self.seed)

    def to_bytes(self) -> bytes:
        """Canonical UTF-8 JSON for the world alone, with no observation data."""
        return json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")

    @classmethod
    def from_bytes(cls, payload: bytes) -> "WorldSpec":
        """Reconstruct a v1 grid only if the entire document agrees with v1."""
        if not isinstance(payload, bytes):
            raise TypeError("Expected UTF-8 bytes for a world specification")
        try:
            document = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_fields)
        except RecursionError as exc:
            raise ValueError("World specification is too deeply nested") from exc
        if not isinstance(document, dict):
            raise ValueError("Expected a world specification object")

        # Never treat a missing engine as the default for legacy callers.
        try:
            spec = cls.from_legacy(
                document["rule"], document["seed"], engine_version=document["engine"]
            )
        except KeyError as exc:
            raise ValueError(f"Missing world.{exc.args[0]}") from exc
        _check_v1(document, asdict(spec))
        return spec

    @property
    def world_id(self) -> str:
        """Stable lookup key. Keep the canonical bytes for exact comparisons."""
        return sha256(self.to_bytes()).hexdigest()
