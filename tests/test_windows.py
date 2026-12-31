from contextlib import closing
import sqlite3

import numpy as np
import pytest

from lab.engine import replay
from lab.plans import ObservationPlan, advance, initialize, latest, start
from lab.windows import run_windows
from lab.world_spec import WorldSpec


@pytest.mark.parametrize("end", [0, 1, 31, 32, 33, 255, 256, 257])
def test_windows(tmp_path, end):
    spec = WorldSpec("B3/S23", 1)
    expected = list(replay(spec.to_world(), end))
    path = tmp_path / "runs.db"
    with closing(sqlite3.connect(path)) as db:
        initialize(db)
        for job in ("continuous", "restart"):
            start(db, job, spec, ObservationPlan(end))
        chunks = list(run_windows(db, "continuous"))
        assert [w.end for w in chunks] == [*range(32, end, 32), end]
        assert latest(db, "continuous").tick == end
    def check(window):
        assert window.frames == tuple(a.tobytes() for a in expected[window.start:window.end+1])
        if window.end == 0:
            assert window.last_activity is None
        else:
            assert window.last_activity == np.mean(expected[window.end] != expected[window.end-1])
    for chunk in chunks:
        check(chunk)
    tick = 0
    while tick < end:
        with closing(sqlite3.connect(path)) as db:
            if tick:
                advance(db, latest(db, "restart"))
            chunk = next(run_windows(db, "restart", chunk_size=17))
            assert chunk.start == tick and chunk.end == min(tick+17, end)
            check(chunk)
            tick = chunk.end
    with closing(sqlite3.connect(path)) as db:
        before = latest(db, "restart")
        final, = run_windows(db, "restart")
        check(final)
        assert latest(db, "restart") == before and before.tick == end
