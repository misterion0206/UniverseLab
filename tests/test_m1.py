"""One offline acceptance path from frozen legacy inputs through paged playback."""
from contextlib import closing
import sqlite3

import pytest

from lab import archive_reader, checkpoints, cycles, plans, retention, selection, writer
from lab.legacy_index import index_backup
from lab.world_spec import WorldSpec
from legacy_samples import backup, hashes, legacy_source, readonly, restore_backup
from reference import universe_pilot as pilot


def test_m1(tmp_path, monkeypatch):
    archive, copy, root = (tmp_path / name for name in ("archive", "copy", "new"))
    root.mkdir()
    path = root / "runs.db"
    with legacy_source(tmp_path / "legacy") as source:
        backup(source, archive)
        before = hashes(archive)
        restore_backup(archive, copy)
        assert index_backup(copy, tmp_path / "map.db") == (6, 1)
        with readonly(copy) as old, closing(sqlite3.connect(path)) as db:
            old.row_factory = sqlite3.Row
            checkpoints.initialize(db)
            selection.initialize(db)
            archive_reader.initialize(db)
            for row in old.execute("SELECT * FROM jobs"):
                if row["engine"] != "1":
                    with pytest.raises(ValueError, match="Unsupported"):
                        plans.import_legacy(db, row)
                else:
                    plans.import_legacy(db, row)
            spec = WorldSpec("B3/S23", 1)
            ends = (0, 1, 31, 32, 33, 255, 256, 257)
            for end in ends:
                plans.start(db, str(end), spec, plans.ObservationPlan(end))
            with writer.hold(db) as lease:
                with monkeypatch.context() as low:
                    low.setattr(retention, "available", lambda root: 0)
                    with pytest.raises(retention.CapacityError):
                        writer.dispatch(db, lease)
                assert plans.latest(db, "v1:1").tick == 64
                assert plans.latest(db, "v1:2").tick == 32
                monkeypatch.setattr(retention, "RESERVE", 0)
                writer.dispatch(db, lease)
        with closing(sqlite3.connect(path)) as db:
            checkpoints.initialize(db)
            with writer.hold(db) as lease:
                for _ in range(8):
                    writer.dispatch(db, lease)
            assert db.execute("SELECT count(*) FROM failures").fetchone() == (0,)
            assert db.execute("SELECT count(*) FROM observations").fetchone() == (14,)
            for key, in db.execute("SELECT job FROM observations"):
                run = checkpoints.recover(db, key)
                world, plan = plans.read_plan(db, key)
                assert run.run.tick == plan.end
                state = pilot.initial(world.seed)
                table = pilot.lookup(world.rule)
                with archive_reader.open_history(root) as reader:
                    for start in range(0, plan.end + 1, 32):
                        stop = min(start + 32, plan.end + 1)
                        block = archive_reader.frames(reader, key, start, stop)
                        assert len(block) == stop - start
                        for tick, frame in enumerate(block, start):
                            if tick:
                                state = pilot.advance(state, table)
                            assert frame == state.tobytes(), (key, tick)
                assert run.state == state.tobytes()
        assert hashes(archive) == before
        assert cycles.scan(spec, 257).cycle is None
        print("M1 directory bytes:", sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))
