"""Read-only expansion of legacy binary 2D worlds. No observation or run state."""
from dataclasses import dataclass, field

from . import engine as runtime


# Keep the v1 contract pinned even if the active engine changes later.
_V1 = "1"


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
