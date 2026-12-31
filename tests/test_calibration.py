import csv

import pytest

from lab.calibration import CASES, probe, scalar_step
from lab.verify import REFERENCE
from reference import universe_pilot as pilot


def test_calibration_is_separate():
    with REFERENCE.open(encoding="utf-8", newline="") as f:
        pairs = {(r["rule"], int(r["seed"])) for r in csv.DictReader(f)}
    assert set(CASES).isdisjoint(pairs)
    assert {rule for rule, _ in CASES} <= {rule for rule, _ in pairs}
    with pytest.raises(ValueError):
        probe("B3/S23", 1)
    row = probe(*CASES[0], end=3, scalar_steps=2)
    assert row["stream_bytes"] == 4 * 32


@pytest.mark.parametrize("rule,seed", CASES)
def test_scalar_against_pilot(rule, seed):
    start = pilot.initial(seed)
    assert scalar_step(start.tobytes(), rule) == pilot.advance(start, pilot.lookup(rule)).tobytes()
