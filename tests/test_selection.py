from contextlib import closing
import sqlite3

import pytest

from lab.selection import choose, initialize, observed, propose


def test_reconstruct_dispositions(tmp_path):
    path = tmp_path / "selections.db"
    proposal = dict(experiment="E1", hypothesis="H1", source="fixture",
                    proposal={"rule": "B3/S23"}, cost_cpu_ms=5)
    state = dict(policy="v1", visible_tick=0, features={"birth": 1},
                 probability=0.1, reason="fixture")
    for _ in range(2):
        with closing(sqlite3.connect(path)) as db, db:
            initialize(db)
            for key in ("select", "reject", "audit", "defer"):
                propose(db, key, **proposal)
                choose(db, key, "initial", action=key, **state)
            observed(db, "select", "obs-1")
    with closing(sqlite3.connect(path)) as db:
        initialize(db)
        assert db.execute("SELECT count(*),sum(cost_cpu_ms) FROM dispositions").fetchone() == (4, 20)
        rows = db.execute("SELECT id,action,observation FROM dispositions").fetchall()
        assert len(rows) == 4
        for key, action, observation in rows:
            assert key == action
            assert observation == ("obs-1" if key == "select" else None)
        with pytest.raises(ValueError):
            observed(db, "reject", "imagined")
        with pytest.raises(ValueError), db:
            choose(db, "reject", "initial", action="audit", **state)
        with pytest.raises(ValueError), db:
            propose(db, "select", **dict(proposal, cost_cpu_ms=7))
        with db:
            choose(db, "defer", "next", action="audit", **state)
        assert db.execute("SELECT action FROM dispositions WHERE id='defer'").fetchone() == ("audit",)
        assert db.execute("SELECT count(*) FROM choices").fetchone() == (5,)
        for p in (0, -1, None, float("nan"), 2):
            with pytest.raises(ValueError):
                choose(db, "defer", "bad", action="audit", **dict(state, probability=p))
