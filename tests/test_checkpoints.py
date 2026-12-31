from contextlib import closing
import sqlite3
import subprocess
import sys

import pytest

from lab import checkpoints as cp, plans, writer
from lab.engine import replay
from lab.world_spec import WorldSpec


SPEC = WorldSpec("B3/S23", 1)


@pytest.fixture(autouse=True)
def isolated_capacity(monkeypatch):
    monkeypatch.setattr(cp.retention, "RESERVE", 0)


def prepare(path):
    with closing(sqlite3.connect(path)) as db:
        cp.initialize(db)
        run = plans.start(db, "a", SPEC, plans.ObservationPlan(65))
        with writer.hold(db) as lease:
            return cp.commit_chunk(db, run, lease=lease)


@pytest.mark.parametrize("phase", ["write", "sync", "rename", "index", "commit"])
def test_process_loss(tmp_path, phase):
    path = tmp_path / "runs.db"
    prepare(path)
    script = """
import os, sqlite3, sys
from lab import checkpoints as cp, plans, writer
db = sqlite3.connect(sys.argv[1])
cp.initialize(db)
def interrupt(phase):
    if phase == sys.argv[2]:
        os._exit(42)
cp.retention.RESERVE = 0
writer.time.time = lambda: 1000  # Expired when the parent reopens the database.
with writer.hold(db) as lease:
    cp.commit_chunk(db, plans.latest(db, 'a'), lease=lease, boundary=interrupt)
"""
    child = subprocess.run([sys.executable, "-c", script, str(path), phase], timeout=30)
    assert child.returncode == 42
    expected = list(replay(SPEC.to_world(), 65))
    with closing(sqlite3.connect(path)) as db:
        cp.initialize(db)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        recovered = cp.recover(db, "a")
        tick = 64 if phase == "commit" else 32
        assert recovered.run.tick == recovered.base == tick
        assert recovered.state == expected[tick].tobytes()
        if phase in ("rename", "index"):
            assert len(list(cp.directory(db).glob("*.bin"))) == 2
        strays = list(cp.directory(db).glob("*.tmp"))
        assert len(strays) == (phase in ("write", "sync"))
        run = recovered.run
        with writer.hold(db) as lease:
            while run.tick < 65:
                run = cp.commit_chunk(db, run, lease=lease)
        assert cp.recover(db, "a").state == expected[65].tobytes()
        assert db.execute("SELECT count(*) FROM checkpoints").fetchone() == (3,)
        assert not list(cp.directory(db).glob("*.tmp"))


def test_bad_checkpoints_and_stale_commit(tmp_path):
    path = tmp_path / "runs.db"
    first = prepare(path)
    with closing(sqlite3.connect(path)) as db:
        cp.initialize(db)
        with writer.hold(db) as lease:
            second = cp.commit_chunk(db, first, lease=lease)
        paths = [cp.directory(db) / (r[0] + ".bin") for r in
                 db.execute("SELECT digest FROM checkpoints ORDER BY tick")]
        paths[1].write_bytes(paths[0].read_bytes())
        state = list(replay(SPEC.to_world(), 64))[-1].tobytes()
        assert cp.recover(db, "a") == cp.Recovery(second, 32, state)
        paths[0].unlink()
        assert cp.recover(db, "a") == cp.Recovery(second, 0, state)
        with writer.hold(db) as lease, pytest.raises(ValueError, match="Stale"):
            cp.commit_chunk(db, first, lease=lease)

        def corrupt(phase):
            if phase == "rename":
                for p in cp.directory(db).glob("*.bin"):
                    if p not in paths:
                        p.write_bytes(b"partial")

        with writer.hold(db) as lease, pytest.raises(ValueError, match="verification"):
            cp.commit_chunk(db, second, lease=lease, boundary=corrupt)
        assert cp.recover(db, "a") == cp.Recovery(second, 0, state)
