from hashlib import sha256

import pytest

from lab.exp002 import frozen_cases, measure, PANEL
from lab.world_spec import WorldSpec


def test_frozen(tmp_path):
    rows = frozen_cases()
    assert len(rows) == 256
    assert len({r["rule"] for r in rows if r["scalar_check"]}) == 32
    changed = tmp_path / "changed.json"
    changed.write_bytes(PANEL.read_bytes().replace(b"R01-S1", b"R99-S1"))
    with pytest.raises(ValueError, match="preregistration"):
        frozen_cases(changed)


def test_calibration_only(monkeypatch):
    # No formal world is evaluated during CI or registration.
    monkeypatch.setattr("lab.exp002.LONG", 46)
    monkeypatch.setattr("lab.exp002.SHORT", 45)
    record, raw = measure(WorldSpec("B258/S01234567", 33), lambda: None,
                          digest=lambda data: sha256(b"collision"))
    assert record["cycle"] == dict(first_repeat=46, entry=16, period=30)
    assert record["repeated_long"] and not record["repeated_short"]
    assert len(raw) == 47 * 32
    assert record["actual_steps"] == 46 and not record["inferred_steps"]


def test_guard_aborts():
    def stop():
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        measure(WorldSpec("B3/S23", 1), stop)
