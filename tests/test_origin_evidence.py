"""Evidence for clauses of the original proposal that earlier tests only touched."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import os
import sqlite3
import sys

import numpy as np
import pytest

from lab import archive_reader, checkpoints as cp, exp002_batch, plans, retention, volume, worlds, writer
from lab.exp002_analysis import summarize


@pytest.mark.skipif(sys.platform != "linux", reason="registered Linux batch")
def test_first_batch_keeps_the_reason_it_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(exp002_batch, "preflight", lambda: [dict(case="control", rule="B3/S23", seed=1)])
    monkeypatch.setattr(os, "nice", lambda n: None)
    (tmp_path / "pause").touch()
    with pytest.raises(RuntimeError, match="Paused"):
        exp002_batch.run(tmp_path)
    with closing(sqlite3.connect(tmp_path / "ledger.db")) as db:
        (status, detail), = db.execute("SELECT status,detail FROM attempts").fetchall()
    assert status == "stopped" and "Paused" in detail


def test_zero_late_repeats_is_a_result():
    found = summarize(["no_repeat"] * 3 + ["early"])
    assert (found["N"], found["D"], found["ratio"], found["lower"], found["upper"]) == (0, 3, 0, 0, 0)
    assert summarize(["early"])["ratio"] is None  # No denominator is a different answer.


@dataclass(frozen=True)
class Walker:
    """A world whose state is a growing set of places and a hidden mood. Nothing in it is an array."""
    seed: int

    def to_bytes(self):
        return json.dumps(dict(family="test-walker", schema=1, seed=self.seed)).encode()

    @classmethod
    def from_bytes(cls, payload):
        return cls(json.loads(payload)["seed"])

    @property
    def world_id(self):
        return sha256(self.to_bytes()).hexdigest()


class SetLaw(worlds.Law):
    size = 512

    def encode(self, state):
        places, mood = state
        return json.dumps([sorted(places), mood]).encode().ljust(self.size)

    def decode(self, raw):
        places, mood = json.loads(raw)
        return frozenset(places), mood


def wander(state):
    places, mood = state
    return places | {(max(places) * 7 + mood) % 97}, mood % 5 + 1


def test_a_state_that_is_no_array_runs_resumes_and_replays(tmp_path, monkeypatch):
    """Only the law object is new. Plans, checkpoints, recovery and history stay as they are."""
    monkeypatch.setattr(retention, "RESERVE", 0)
    monkeypatch.setitem(worlds.FAMILIES, ("test-walker", 1), (Walker, lambda spec: SetLaw(
        spec, (), "", "sorted-json", "bitwise", lambda: (frozenset({spec.seed}), 1), wander,
        valid=lambda s: True, active=lambda s: len(s[0]))))
    spec, states = Walker(3), [(frozenset({3}), 1)]
    for _ in range(70):
        states.append(wander(states[-1]))
    assert len({mood for _, mood in states}) == 5  # The hidden part really matters.
    with closing(sqlite3.connect(tmp_path / "runs.db")) as db:
        cp.initialize(db)
        run = plans.start(db, "walk", spec, plans.ObservationPlan(70))
        with writer.hold(db) as lease:
            run = cp.commit_chunk(db, run, lease=lease)
            run = cp.commit_chunk(db, run, lease=lease)
            newest = max((tmp_path / "checkpoints").glob("*.bin"), key=lambda p: p.stat().st_mtime_ns)
            newest.write_bytes(b"lost")
            recovered = cp.recover(db, "walk")
            law = worlds.law(spec)
            assert (recovered.run.tick, law.decode(recovered.state)) == (64, states[64])
            run = cp.commit_chunk(db, run, lease=lease)
        assert run.tick == 70
        shown = archive_reader.frames(db, "walk", 50, 71)
    assert [law.decode(raw) for raw in shown] == states[50:]


def test_turning_a_volume_first_or_last_gives_the_same_world():
    """The 26 neighbours have no preferred axis, so the law commutes with every turn of the cube."""
    lut = volume.table("3D:B5/S4,5")
    start = np.random.default_rng(5).random((6, 7, 8)) < 0.2
    start = start.astype(np.uint8)
    later = volume.step(volume.step(start, lut), lut)
    assert 0 < later.sum() < later.size
    for axes in ((0, 1), (0, 2), (1, 2)):
        for turns in (1, 2, 3):
            turned = np.ascontiguousarray(np.rot90(start, turns, axes))
            found = volume.step(volume.step(turned, lut), lut)
            assert np.array_equal(found, np.rot90(later, turns, axes))
