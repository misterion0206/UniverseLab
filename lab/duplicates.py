"""Has this experiment been done? Compares worlds that can be run, never their descriptions.

from lab.duplicates import relate; relate(worlds, end)
python -m lab.duplicates NNN        how one registered experiment relates to all earlier ones

Two worlds are the same when law, start, size and numerics are equal, whatever they are called and
whichever program would run them. Wording cannot hide a repeat, and cannot create one.
"""
from functools import lru_cache
import json
import re
import sys

from . import observatory
from .density import DensityWorld
from .field import FieldWorld
from .graph import GraphWorld
from .volume import VolumeWorld
from .world_spec import WorldSpec

LAW = ("rule", "feed", "kill", "diffusion_u", "diffusion_v")
DRAWN = ("seed", "topology_seed")       # New draws of the same conditions are a replication.


def canon(world):
    """Law, conditions and draws of a world as plain values, the same for both 2D classes."""
    if isinstance(world, WorldSpec):
        found = dict(family="grid", rule=world.rule, seed=world.seed, size=tuple(world.shape_yx),
                     cutoff=world.initialization.on_if_below)
    elif isinstance(world, DensityWorld):
        found = dict(family="grid", rule=world.rule, seed=world.seed, size=(72, 128), cutoff=world.cutoff)
    elif isinstance(world, VolumeWorld):
        found = dict(family="volume", rule=world.rule, seed=world.seed, size=tuple(world.shape_zyx), cutoff=world.cutoff)
    elif isinstance(world, GraphWorld):
        found = dict(family="graph", rule=world.rule, seed=world.seed, size=tuple(world.sizes), cutoff=world.cutoff,
                     topology=world.topology, topology_seed=world.topology_seed, memory=world.memory)
    elif isinstance(world, FieldWorld):
        found = dict(family="field", feed=world.feed, kill=world.kill, diffusion_u=world.diffusion_u,
                     diffusion_v=world.diffusion_v, seed=world.seed, size=tuple(world.shape_yx), grain=world.grain,
                     substeps=world.substeps, precision=world.precision)
    else:
        raise ValueError(f"Unknown kind of world: {type(world).__name__}")
    return tuple(sorted(found.items(), key=lambda item: item[0]))


def conditions(world):
    return tuple((k, v) for k, v in world if k not in LAW and k not in DRAWN)


@lru_cache(maxsize=None)
def registered(number):
    """(worlds, conditions, last step) of an experiment that has a committed panel."""
    rows, variants, end = observatory.plan(number)
    worlds = frozenset(canon(w) for row in rows.values() for _, w in variants(row))
    return worlds, frozenset(map(conditions, worlds)), end


def numbers():
    return sorted(m[1] for p in observatory.DOCS.glob("*-panel.json") if (m := re.fullmatch(r"(\d{3})-panel", p.stem)))


def compare(worlds, end, number):
    old, settings, old_end = registered(number)
    mine = {canon(w) for w in worlds}
    asked, shared = {conditions(w) for w in mine}, len(mine & old)
    differ = sorted({k for a in asked - settings for k in closest(a, settings)})
    if shared == len(mine) and end <= old_end:
        relation = "same"          # Nothing would be learned that the record does not already hold.
    elif shared == len(mine):
        relation = "longer"
    elif shared:
        relation = "partly done"
    elif asked <= settings and end == old_end:
        relation = "replication"   # Same conditions, new rules or new draws.
    elif len(differ) + (end != old_end) == 1 and "family" not in differ:
        relation = "near"
    else:
        relation = "new"
    return dict(experiment=f"EXP-{number}", relation=relation, shared=shared, worlds=len(mine),
                differ=differ + (["end"] if end != old_end else []))


def closest(mine, settings):
    """The conditions that differ from the most similar registered set."""
    mine = dict(mine)
    return min(([k for k in sorted(mine.keys() | dict(s).keys()) if mine.get(k) != dict(s).get(k)] for s in settings),
               key=len)


RANK = ("same", "longer", "partly done", "replication", "near", "new")


def relate(worlds, end, among=None):
    """Closest earlier experiments first. An empty proposal is refused, not called a repeat."""
    worlds = list(worlds)
    if not worlds or type(end) is not int or end < 1:
        raise ValueError("A proposal needs worlds and a last step")
    found = [compare(worlds, end, n) for n in (numbers() if among is None else among)]
    return sorted(found, key=lambda r: (RANK.index(r["relation"]), -r["shared"], len(r["differ"])))


def main(args):
    if len(args) != 1 or args[0] not in numbers():
        raise SystemExit(__doc__)
    rows, variants, end = observatory.plan(args[0])
    print(json.dumps(relate((w for row in rows.values() for _, w in variants(row)), end,
                            [n for n in numbers() if n < args[0]]), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
