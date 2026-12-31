import csv
from hashlib import sha256
import sqlite3

import pytest

from lab.cycles import Cycle, scan
from lab.verify import REFERENCE
from lab.world_spec import WorldSpec
from reference import universe_pilot as pilot


def reference(spec, end):
    state = pilot.initial(spec.seed)
    table = pilot.lookup(spec.rule)
    seen = {}
    for tick in range(end + 1):
        key = state.tobytes()
        if key in seen:
            return Cycle(tick, seen[key], tick - seen[key])
        seen[key] = tick
        state = pilot.advance(state, table)
    return None


@pytest.mark.parametrize("rule,seed,end", [
    ("B/S012345678", 1, 0), ("B/S012345678", 1, 1), ("B8/S", 3, 10),
    ("B3/S23", 1, 9), ("B258/S01234567", 33, 46)])
def test_collision(rule, seed, end):
    spec = WorldSpec(rule, seed)
    result = scan(spec, end, digest=lambda raw: sha256(b"same"))
    assert result.cycle == reference(spec, end)
    if end:
        assert result.compared > 0


def test_index_limit():
    with pytest.raises(sqlite3.OperationalError, match="full"):
        scan(WorldSpec("B3/S23", 1), 512, index_limit=16384)


# Rows 0, 4, 8 and so on form part 0. Found and not found within 256 steps.
PARTS = ((42, 118), (42, 118), (41, 119), (41, 119))


def test_parts_add_up():
    assert tuple(map(sum, zip(*PARTS))) == (166, 474)


@pytest.mark.parametrize("part", range(len(PARTS)))
def test_posthoc_recurrence(part):
    found = absent = peak = 0
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        for row in list(csv.DictReader(stream))[part::len(PARTS)]:
            spec = WorldSpec(row["rule"], int(row["seed"]))
            result = scan(spec, 256)
            assert result.cycle == reference(spec, 256), spec
            peak = max(peak, result.index_bytes)
            if result.cycle:
                found += 1
            else:
                absent += 1
    print(f"repeated={found} undetected={absent} peak_index_bytes={peak}")
    assert (found, absent) == PARTS[part]
