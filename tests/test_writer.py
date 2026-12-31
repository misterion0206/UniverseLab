from contextlib import closing
import socket
import sqlite3
import subprocess
import sys

import pytest

from lab import checkpoints as cp, plans, writer
from lab.world_spec import WorldSpec


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.retention, 'RESERVE', 0)
    with closing(sqlite3.connect(tmp_path / "runs.db")) as db:
        cp.initialize(db)
        for i, job in enumerate(("a", "b"), 1):
            plans.start(db, job, WorldSpec("B3/S23", i), plans.ObservationPlan(33))
        yield db


def test_two_ports_one_directory(db, tmp_path):
    with socket.socket() as first, writer.hold(db) as lease:
        first.bind(("127.0.0.1", 0))
        script = """
import sqlite3, sys, socket
from lab import writer
with socket.socket() as other:
    other.bind(("127.0.0.1", 0))
    assert other.getsockname()[1] != int(sys.argv[2])
    db = sqlite3.connect(sys.argv[1])
    try:
        with writer.hold(db):
            raise AssertionError("second writer")
    except writer.LostLease:
        pass
"""
        subprocess.run([sys.executable, "-c", script, str(tmp_path / "runs.db"),
                        str(first.getsockname()[1])], timeout=30, check=True)
        writer.check(db, lease)


def test_expiry_during_commit_and_takeover(db, tmp_path, monkeypatch):
    clock = [1]
    monkeypatch.setattr(writer.time, "time", lambda: clock[0])
    run = plans.latest(db, "a")

    def expire(phase):
        if phase == "index":
            clock[0] = 100

    with closing(sqlite3.connect(tmp_path / "runs.db")) as other:
        with writer.hold(db, seconds=5) as stale:
            writer.renew(db, stale, seconds=10)
            clock[0] = 7
            with pytest.raises(writer.LostLease):
                cp.commit_chunk(db, run, lease=stale, boundary=expire)
            assert plans.latest(db, "a") == run
            with writer.hold(other) as fresh:
                assert fresh.generation > stale.generation
                with pytest.raises(writer.LostLease):
                    cp.commit_chunk(db, run, lease=stale)
                cp.commit_chunk(other, run, lease=fresh)


def test_persistent_backoff_and_isolation(db, monkeypatch):
    clock = [10]
    monkeypatch.setattr(writer.time, "time", lambda: clock[0])
    real = cp.commit_chunk

    def fail_one(db, run, **kwargs):
        if run.job == "a":
            raise OSError("temporary")
        return real(db, run, **kwargs)

    monkeypatch.setattr(cp, "commit_chunk", fail_one)
    for now in (10, 10, 11, 13, 17, 999):
        clock[0] = now
        with writer.hold(db) as lease:
            writer.dispatch(db, lease)
    assert plans.latest(db, "b").tick == 33
    assert plans.latest(db, "a") == plans.RunRecord("a", 4, 0)
    assert db.execute("SELECT retry_at FROM failures ORDER BY attempt").fetchall() == [
        (11,), (13,), (17,), (None,)]
