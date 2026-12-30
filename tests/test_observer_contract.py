"""Keep the existing baseline reproducible while allowing other laws to evolve."""
import csv
import hashlib
import json

import numpy as np
import pytest

from lab import engine, research, store
from lab.verify import REFERENCE


def test_frozen_pilot_identity():
    spec = json.loads(REFERENCE.with_name("pilot-v1.json").read_text(encoding="utf-8"))
    assert REFERENCE.name == spec["input"]
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == spec["sha256"]
    with REFERENCE.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == spec["rows"]
    assert len({r["rule"] for r in rows}) == spec["distinct_rules"]
    seed = int(rows[0]["seed"])
    world = engine.World(rows[0]["rule"], seed)
    frame = engine.initial(world)
    law = spec["world"]
    assert list(frame.shape) == law["shape_yx"]
    assert str(frame.dtype) == law["dtype"]
    values = np.fromiter(engine.draws(seed, frame.size), dtype=np.uint32)
    assert np.array_equal(frame.ravel(), values < law["initialization"]["on_if_below"])
    assert set(spec["observation"]["digest_steps"]) == {
        int(k.split("_t")[1]) for k in rows[0] if k.startswith("sha256_t")
    }


@pytest.mark.parametrize("rule", ["B258/S01234567", engine.VOLUME, engine.FIELD, engine.GRAPH])
def test_observation_and_horizon_do_not_change_the_world(rule):
    """Compare a paused, observed run with a longer uninterrupted fresh replay."""
    spec = engine.World(rule, 33)
    short = engine.replay(spec, 47)
    first = [next(short) for _ in range(17)]
    saved = [a.tobytes() for a in first]
    research.observe(first)
    # A viewer elsewhere may request non-monotonic time windows.
    for end in (46, 0, 16):
        assert len(list(engine.replay(spec, end))) == end + 1
    assert [a.tobytes() for a in first] == saved
    paused = first + list(short)
    longer = list(engine.replay(spec, 80))
    assert len(paused) == 48
    for left, right in zip(paused, longer[:48], strict=True):
        assert left.tobytes() == right.tobytes()


def test_reopened_worker_and_independent_replay_agree(tmp_path):
    world = engine.World("B3/S23", 1)
    frames = list(engine.replay(world, 256))
    db = store.connect(tmp_path)
    try:
        store.enqueue(db, world.rule, "contract", world.seed)
        for tick in range(32, 257, 32):
            assert store.chunk(db, tmp_path)
            row = db.execute("SELECT * FROM jobs").fetchone()
            assert row["tick"] == tick
            assert row["digest"] == store.fingerprint(row, tick, frames[tick].tobytes())
            if tick < 256:
                db.close()
                db = store.connect(tmp_path)
                if tick == 96:
                    (tmp_path / f"{row['id']}-{tick}.bin").unlink()
        assert row["state"] == "done"
        assert json.loads(row["report"])["activity"] == research.observe(frames)["activity"]
    finally:
        db.close()
