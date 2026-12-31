import json

import pytest

from lab.density import DensityWorld
from lab.exp003 import CALIBRATION, PANEL, contrast, encode, measure, verify
from lab.sampler import panel as exp002_panel, population


def test_panel_is_new_and_reproducible():
    raw = PANEL.read_bytes()
    assert raw == encode()
    pairs = json.loads(raw)["pairs"]
    rules, seeds = {p["rule"] for p in pairs}, {p["seed"] for p in pairs}
    assert (len(pairs), len(rules), len(seeds)) == (256, 32, 8)
    assert len({p["rule"] for p in pairs if p["scalar_check"]}) == 32
    old = exp002_panel()["cases"]
    assert not rules & {row["rule"] for row in old}
    assert not seeds & ({row["seed"] for row in old} | {seed for _, seed in CALIBRATION})
    assert rules <= set(population())  # Excludes every pilot rule.


def test_measure_and_verify():
    # Known EXP-002 calibration case, not in the formal panel.
    world = DensityWorld("B258/S01234567", 33)
    record, stream = measure(world, lambda: None, end=46)
    assert record["cycle"] == dict(first_repeat=46, entry=16, period=30)
    assert verify(world, record, stream, lambda: None) == 47
    short, short_stream = measure(world, lambda: None, end=45)
    assert not short["repeated"] and stream.startswith(short_stream)
    with pytest.raises(ValueError, match="Cycle"):
        verify(world, {**record, "cycle": dict(first_repeat=46, entry=15, period=31)},
               stream, lambda: None)
    with pytest.raises(ValueError, match="Pilot mismatch at 0"):
        verify(DensityWorld(world.rule, world.seed, 2**28), record, stream, lambda: None)
    with pytest.raises(ValueError, match="Damaged"):
        verify(world, record, stream[:-1] + b"x", lambda: None)


def test_guard_aborts():
    def stop():
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        measure(DensityWorld("B3/S23", 41001), stop, end=1)


def table(low):
    pairs = [dict(pair=f"{r}{s}", rule=r, seed=s) for r in "abc" for s in (1, 2, 3)]
    outcomes = {(p["pair"], level): level == "low" and p["pair"] in low
                for p in pairs for level in ("low", "base")}
    return pairs, outcomes


def test_contrast():
    pairs, outcomes = table({"a1", "b2", "c3"})
    result = contrast(pairs, outcomes)
    assert result["mean"] == 1 and result["positive"] == 3 and result["supported"]
    # A single rule, or a single shared seed, cannot carry the claim.
    assert not contrast(*table({"a1", "a2", "a3"}))["supported"]
    assert not contrast(*table({"a1", "b1", "c1"}))["supported"]
    assert not contrast(*table(set()))["supported"]
    # A missing world is not a negative result.
    outcomes["a1", "low"] = None
    result = contrast(pairs, outcomes)
    assert result["missing"] == ["a1"] and result["mean"] is result["supported"] is None
