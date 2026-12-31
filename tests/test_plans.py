from contextlib import closing
import sqlite3

import pytest

from lab import plans
from lab.engine import replay
from lab.world_spec import WorldSpec
from legacy_samples import legacy_source, readonly


def test_attempts_preserve_plan(tmp_path):
    path = tmp_path / "runs.db"
    world = WorldSpec("B3/S23", 1)
    short = plans.ObservationPlan(33, stride=2)
    with closing(sqlite3.connect(path)) as db:
        plans.initialize(db)
        run = plans.start(db, "a", world, short)
        plans.start(db, "b", world, plans.ObservationPlan(257, phase="posthoc"))
        committed = plans.advance(db, run, tick=32)
    with closing(sqlite3.connect(path)) as db:
        plans.initialize(db)
        retry = plans.advance(db, committed)
        assert retry == plans.RunRecord("a", 2, 32)
        with pytest.raises(ValueError, match="Stale"):
            plans.advance(db, committed, tick=33)
        for tick in (0, True, 32, 34):
            with pytest.raises(ValueError):
                plans.advance(db, retry, tick=tick)
        final = plans.advance(db, retry, tick=33)
        with pytest.raises(ValueError, match="complete"):
            plans.advance(db, final)
        assert db.execute("SELECT count(*),count(DISTINCT world) FROM observations").fetchone() == (2, 1)
        assert plans.read_plan(db, "a") == (world, short)
        assert plans.read_plan(db, "b")[1].end == 257
        assert plans.latest(db, "b").tick == 0
        with pytest.raises(sqlite3.IntegrityError), db:
            db.execute("UPDATE observations SET plan='{}'")
        # Playback only consumes frames. Taking a different slice cannot advance a run.
        frames = list(replay(world.to_world(), 33))
        for stride in (1, 2, 4):
            spec, _ = plans.read_plan(db, "b")
            shown = list(replay(spec.to_world(), 33))[::stride]
            assert [f.tobytes() for f in shown] == [f.tobytes() for f in frames[::stride]]
        assert plans.latest(db, "a") == final


def test_legacy_plan(tmp_path):
    with legacy_source(tmp_path / "source") as root, readonly(root) as old, \
            closing(sqlite3.connect(":memory:")) as db:
        old.row_factory = sqlite3.Row
        plans.initialize(db)
        for row in old.execute("SELECT * FROM jobs"):
            if row["engine"] != "1":
                with pytest.raises(ValueError):
                    plans.import_legacy(db, row)
                continue
            run = plans.import_legacy(db, row)
            assert run.tick == row["tick"]
            assert plans.read_plan(db, run.job)[1] == plans.ObservationPlan(256, phase="legacy")
