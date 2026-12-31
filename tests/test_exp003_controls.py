import numpy as np
import pytest

from lab.density import DensityWorld
from lab.exp003 import CALIBRATION, CUTOFFS, measure
from lab.exp003_controls import controls, dead_border
from reference import universe_pilot as pilot


def test_dead_border_differs_only_at_the_edge():
    state = np.random.default_rng(7).integers(0, 2, (72, 128), dtype=np.uint8)
    lut = pilot.lookup("B3/S23")
    wrong, right = dead_border(state, lut), pilot.advance(state, lut)
    assert np.array_equal(wrong[1:-1, 1:-1], right[1:-1, 1:-1])
    assert not np.array_equal(wrong, right)


@pytest.mark.parametrize("rule,seed", CALIBRATION[:2])
def test_wrong_laws_are_rejected(rule, seed):
    for level, cutoff in CUTOFFS.items():
        _, stream = measure(DensityWorld(rule, seed, cutoff), lambda: None, end=64)
        found = controls(dict(rule=rule, seed=seed, level=level, cutoff=cutoff), stream)
        assert found["right_law"] is None
        assert found["other_density"] == 0
        assert found["dead_border"] is not None and found["dead_border"] >= 1
