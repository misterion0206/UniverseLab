from contextlib import closing
from array import array
import sqlite3

import pytest

from lab import checkpoints as cp, plans, retention, scheduler, selection, writer
from lab.engine import replay
from lab.world_spec import WorldSpec


@pytest.fixture
def db(tmp_path):
    with closing(sqlite3.connect(tmp_path / "runs.db")) as db:
        cp.initialize(db)
        selection.initialize(db)
        with db:
            selection.propose(db, "a", experiment="experiment", hypothesis="test",
                              source="local", proposal={"rule": "B3/S23"}, cost_cpu_ms=1)
            selection.choose(db, "a", "initial", policy="audit-v1", visible_tick=0,
                             features={}, probability=0.2, action="audit", reason="sample")
        scheduler.schedule(db, ["a"], plans.ObservationPlan(64))
        yield db


@pytest.mark.parametrize("budget,tier", [(0, "B"), (8192, "C"), (100000, "D")])
def test_preserve_evidence(db, monkeypatch, budget, tier):
    monkeypatch.setattr(retention, "available", lambda root: retention.METADATA + budget)
    with writer.hold(db) as lease:
        run = cp.commit_chunk(db, plans.latest(db, "a"), lease=lease)
    spec, _ = plans.read_plan(db, "a")
    raw = list(replay(spec.to_world(), 32))[-1].tobytes()
    assert cp.recover(db, "a").state == raw
    assert db.execute("""SELECT tier,source,decision,verified,length(fragment)
                         FROM retention""").fetchone() == (
        tier, "local", "audit", tier != "D", None if tier == "B" else 128)
    assert db.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == int(tier == "D")
    with db:
        db.execute("UPDATE retention SET digest='bad'")
    with pytest.raises(ValueError, match="differs"):
        cp.recover(db, run.job)


def test_fail_closed(db, monkeypatch):
    unknown = plans.start(db, "u", WorldSpec("B3/S23", 1), plans.ObservationPlan(32))
    run = plans.latest(db, "a")
    with writer.hold(db) as lease:
        monkeypatch.setattr(retention, "available", lambda root: 0)
        with pytest.raises(retention.CapacityError):
            writer.dispatch(db, lease)
        monkeypatch.setattr(retention, "available", lambda root: retention.METADATA)
        with pytest.raises(retention.CapacityError):
            cp.commit_chunk(db, unknown, lease=lease)
        monkeypatch.setattr(retention, "replay", lambda world, tick: [array("B", [255])])
        with pytest.raises(ValueError, match="mismatch"):
            cp.commit_chunk(db, run, lease=lease)
    assert not cp.directory(db).exists()
    assert plans.latest(db, "a") == run and plans.latest(db, "u") == unknown


def test_quota_counts_temporary_files_and_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "RESERVE", 0)
    monkeypatch.setattr(retention, "LIMIT", 1000)
    for name in ("runs.db-wal", "partial.tmp", "model.bin"):
        (tmp_path / name).write_bytes(bytes(200))
    assert retention.available(tmp_path) == 400
