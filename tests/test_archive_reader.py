from contextlib import closing
import sqlite3

import pytest

from lab import archive_reader as reader, plans, selection
from lab.engine import replay
from lab.world_spec import WorldSpec


@pytest.fixture
def archive(tmp_path):
    with closing(sqlite3.connect(tmp_path / "runs.db")) as db:
        plans.initialize(db)
        selection.initialize(db)
        reader.initialize(db)
        for i in range(1, 36):
            key = f"job-{i:02}"
            spec = WorldSpec("B3/S23", i)
            with db:
                selection.propose(db, key, experiment=f"E{i}", hypothesis="fixture",
                                  source="test", proposal={"rule": spec.rule}, cost_cpu_ms=0)
            run = plans.start(db, key, spec, plans.ObservationPlan(65))
            plans.advance(db, run, tick=65)
        with db:
            future = spec.to_bytes().replace(b'"engine":"1"', b'"engine":"future"')
            assert future != spec.to_bytes()
            db.execute("INSERT INTO observations VALUES('unknown','opaque',?,?)",
                       (future, '{"end":0}'))
            plans._record(db, "unknown", 1, 0)
    with reader.open_history(tmp_path) as db:
        yield db


def test_pages(archive):
    first = reader.page(archive)
    second = reader.page(archive, after=first[-1]["job"])
    assert len(first) == 30 and len(second) == 6
    assert len({row["job"] for row in first + second}) == 36
    target = second[3]
    for key in ("experiment", "world", "seed"):
        assert reader.page(archive, **{key: target[key]}) == [target]
    assert reader.page(archive, engine="future") == [second[-1]]
    with pytest.raises(ValueError):
        reader.page(archive, limit=31)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        archive.execute("CREATE TABLE bad(i)")


def test_committed_slices(archive):
    parts = [reader.frames(archive, "job-34", i, min(66, i+32)) for i in (0, 32, 64)]
    world = WorldSpec("B3/S23", 34).to_world()
    assert sum(parts, ()) == tuple(a.tobytes() for a in replay(world, 65))
    for start, end in ((0, 33), (-1, 0), (3, 3), (65, 67)):
        with pytest.raises(ValueError):
            reader.frames(archive, "job-34", start, end)
    with pytest.raises(ValueError, match="Unsupported.*future"):
        reader.frames(archive, "unknown", 0, 1)
