"""M1a acceptance: replay every EXP-001 world from its saved v1 specification."""
import csv
from hashlib import sha256
import json

import numpy as np
import pytest

from lab import engine
from lab.verify import REFERENCE
from lab.world_spec import WorldSpec


def _pilot_fields(world, frames):
    """Measure the restored trace, preserving EXP-001's conditional blank fields."""
    flips = np.count_nonzero(frames[1:] != frames[:-1], axis=(1, 2))
    early = int(flips[48:64].sum())
    late = int(flips[240:256].sum())
    sites = frames[0].size * 16
    quiet = early * 20 < sites

    lag = next((n for n in range(1, 17)
                if np.array_equal(frames[-1], frames[-1 - n])), "")
    start = period = ""
    # The pilot performed a full repeat search only for this subgroup.
    if quiet and not lag:
        seen = {}
        for tick, frame in enumerate(frames):
            key = frame.tobytes()
            if key in seen:
                start = seen[key]
                period = tick - start
                break
            seen[key] = tick

    return {
        "panel": "pilot" if world.seed <= 32 else "followup",
        "rule": world.rule,
        "seed": world.seed,
        "changes_49_64": early,
        "changes_241_256": late,
        "early_below_5pct": quiet,
        "late_at_least_5pct": late * 20 >= sites,
        "final_active": int(frames[-1].sum()),
        "period_up_to_16_at_256": lag,
        "extra_check_start": start,
        "extra_check_period": period,
        "sha256_t64": sha256(frames[64].tobytes()).hexdigest(),
        "sha256_t256": sha256(frames[256].tobytes()).hexdigest(),
    }


# Every row belongs to exactly one part, so the parts can run side by side.
PARTS = 4


def _pilot():
    pilot = json.loads(REFERENCE.with_name("pilot-v1.json").read_text(encoding="utf-8"))
    assert sha256(REFERENCE.read_bytes()).hexdigest() == pilot["sha256"]
    with REFERENCE.open(newline="", encoding="utf-8") as f:
        return pilot, list(csv.DictReader(f))


def test_parts_cover_every_distinct_world():
    pilot, rows = _pilot()
    assert len(rows) == pilot["rows"] == 640
    assert len({r["rule"] for r in rows}) == pilot["distinct_rules"] == 68
    parts = [(r["rule"], int(r["seed"])) for k in range(PARTS) for r in rows[k::PARTS]]
    assert sorted(parts) == sorted((r["rule"], int(r["seed"])) for r in rows)
    ids = {WorldSpec.from_legacy(rule, seed, engine_version=pilot["engine"]).world_id
           for rule, seed in parts}
    assert len(ids) == 640


@pytest.mark.parametrize("part", range(PARTS))
def test_full_pilot_from_saved_specs(tmp_path, part):
    pilot, rows = _pilot()
    rows = rows[part::PARTS]
    assert len(rows) == 640 // PARTS

    ids = set()
    for row in rows:
        original = engine.World(row["rule"], int(row["seed"]))
        spec = WorldSpec.from_legacy(original.rule, original.seed, engine_version=pilot["engine"])
        world_id = spec.world_id
        assert world_id not in ids, original
        ids.add(world_id)
        path = tmp_path / f"{world_id}.json"
        path.write_bytes(spec.to_bytes())

        restored = WorldSpec.from_bytes(path.read_bytes())
        assert restored.world_id == world_id, original
        assert restored.to_bytes() == spec.to_bytes(), original
        resolved = restored.to_world()
        assert resolved == original

        # Only the restored world supplies measurements. The legacy replay is
        # one step longer so an endpoint-dependent change cannot go unnoticed.
        frames = np.stack(list(engine.replay(resolved, end=256)))
        assert frames.shape == (257, 72, 128), original
        assert frames.dtype == np.uint8, original
        longer = engine.replay(original, end=257)
        for tick, frame in enumerate(frames):
            legacy = next(longer, None)
            assert legacy is not None, (original, tick)
            assert legacy.dtype == frame.dtype and np.array_equal(frame, legacy), (original, tick)
        assert next(longer, None) is not None, original
        assert next(longer, None) is None, original

        actual = {key: str(value) for key, value in _pilot_fields(resolved, frames).items()}
        assert actual == row, original

    print(f"{len(ids)} saved specs, {len(rows) * len(rows[0])} fields, "
          f"{len(rows) * 2} frame hashes, {len(rows) * 257} shared frames matched")
