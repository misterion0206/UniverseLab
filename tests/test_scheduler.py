from contextlib import closing
import sqlite3

import pytest

from lab import plans, scheduler, selection
from lab.engine import replay
from lab.windows import run_windows


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        plans.initialize(conn)
        selection.initialize(conn)
        yield conn


def submit(db, key, proposal, action="select"):
    with db:
        selection.propose(db, key, experiment="paired", hypothesis="H", source=key,
                          proposal=proposal, cost_cpu_ms=1)
        selection.choose(db, key, "initial", policy="fixed", visible_tick=0, features={},
                         probability=1, action=action, reason="test")


@pytest.mark.parametrize("proposal", [
    {"rule": "B3/S23", "seed": 7}, {"rule": "B3/S23", "pattern": [[1]]},
    {"rule": "B3/S23", "parent": "past"}, {"rule": "B3/S23", "action": "write"},
    {"rule": "exec('pass')"}, {"rule": None}, {"rule": "B0/S"}, {"program": "step()"},
])
def test_refuse_before_draw(db, monkeypatch, proposal):
    submit(db, "a", {"rule": "B3/S23"})
    submit(db, "b", proposal)
    monkeypatch.setattr(scheduler.secrets, "randbelow", lambda n: pytest.fail("early draw"))
    with pytest.raises(ValueError, match="rule"):
        scheduler.schedule(db, ["a", "b"], plans.ObservationPlan(33))
    assert db.execute("SELECT count(*) FROM observations").fetchone() == (0,)


def test_pair_and_paused_resume(db):
    submit(db, "a", {"rule": "B3/S23"})
    submit(db, "b", {"rule": "B36/S23"})
    plan = plans.ObservationPlan(33, phase="registered")
    scheduler.schedule(db, ["a", "b"], plan)
    a, b = [plans.read_plan(db, key)[0] for key in ("a", "b")]
    assert a.seed == b.seed and a.world_id != b.world_id
    first = next(run_windows(db, "a"))
    submit(db, "new-model", {"rule": "B2/S"})
    scheduler.schedule(db, ["new-model"], plan)
    with pytest.raises(ValueError, match="frozen"):
        scheduler.schedule(db, ["a"], plan)
    submit(db, "blocked", {"rule": "B3/S23"}, "reject")
    with pytest.raises(ValueError, match="not open"):
        scheduler.schedule(db, ["blocked"], plan)
    plans.advance(db, plans.latest(db, "a"))
    last, = run_windows(db, "a")
    assert first.frames + last.frames[1:] == tuple(f.tobytes() for f in replay(a.to_world(), 33))
    paired = list(run_windows(db, "b"))
    assert first.frames[0] == paired[0].frames[0]
    assert paired[-1].frames[-1] == list(replay(b.to_world(), 33))[-1].tobytes()
