import json

import numpy as np
import pytest

from lab.calibration import scalar_step
from lab.density import DensityWorld
from lab.engine import World, replay
from lab.exp003 import pilot_initial
from lab.world_spec import WorldSpec



def test_legacy_equivalence():
    for a, b in zip(DensityWorld("B3/S23", 7).replay(32), replay(World("B3/S23", 7), 32), strict=True):
        np.testing.assert_array_equal(a, b)

def test_nested_initial_states():
    states = [DensityWorld("B3/S23", 7, c).initial() for c in (0, 2**30, 2**31, 2**32)]
    assert not states[0].any()
    assert states[-1].all()
    for a, b in zip(states, states[1:]):
        assert np.all(a <= b)

@pytest.mark.parametrize("cutoff", [-1, 2**32+1, True, 1.5])
def test_invalid_cutoff(cutoff):
    with pytest.raises(ValueError):
        DensityWorld("B3/S23", 7, cutoff)


@pytest.mark.parametrize("cutoff", [2**28, 1202590843, 2**31])
def test_density_is_the_only_change(cutoff):
    # Pure Python initial states and literal cell updates, sharing no engine code.
    raw = pilot_initial(41001, cutoff).tobytes()
    for frame in DensityWorld("B36/S23", 41001, cutoff).replay(8):
        assert frame.tobytes() == raw
        raw = scalar_step(raw, "B36/S23")


def test_identity():
    legacy = DensityWorld("B3/S23", 1)
    assert legacy.to_bytes() == WorldSpec("B3/S23", 1).to_bytes()
    low = DensityWorld("B3/S23", 1, 2**28)
    assert low.world_id != legacy.world_id
    a, b = json.loads(legacy.to_bytes()), json.loads(low.to_bytes())
    assert (a.pop("schema"), b.pop("schema")) == (1, 2)
    assert a["initialization"].pop("on_if_below") == 1202590843
    assert b["initialization"].pop("on_if_below") == 2**28
    assert a == b
    for world in (legacy, low):
        assert DensityWorld.from_bytes(world.to_bytes()) == world
    with pytest.raises(ValueError):
        WorldSpec.from_bytes(low.to_bytes())


@pytest.mark.parametrize("old,new", [
    (b'"schema":2', b'"schema":1'), (b'"engine":"1"', b'"engine":"2"'),
    (b'"periodic"', b'"zero"'), (b'"seed":1', b'"seed":1.0'), (b'{"', b'{ "')])
def test_altered_document(old, new):
    payload = DensityWorld("B3/S23", 1, 2**28).to_bytes()
    assert old in payload
    with pytest.raises(ValueError):
        DensityWorld.from_bytes(payload.replace(old, new, 1))
