from contextlib import closing
import json
import sqlite3

import pytest

from lab.evidence import initialize, append
from lab.world_spec import WorldSpec


def test_versions_and_history(tmp_path):
    path = tmp_path / "history.db"
    world = WorldSpec("B258/S01234567", 33).world_id
    with closing(sqlite3.connect(path)) as db:
        initialize(db)
        raw = dict(run="fixture", state_ref="step-16,46", equal=True)
        obs = append(db, world, "observation", "legacy", raw)
        a, b = [append(db, world, "analysis", v, dict(metric="gap", value=30),
                       citations=[obs]) for v in ("v1", "v2")]
        text = dict(text="minimum period 30", alternative="shorter cycle", scope="one run")
        claim = append(db, world, "claim", "1", text, citations=[a, b])
        corrected = append(db, world, "correction", "2",
                           dict(text, text="period divides 30", reason="minimality untested"),
                           replaces=claim, citations=[obs])
        assert db.execute("SELECT id FROM active_claims").fetchall() == [(corrected,)]
        append(db, world, "withdrawal", "3", dict(reason="verification pending"), replaces=corrected)
    with closing(sqlite3.connect(path)) as db:
        initialize(db)
        assert not db.execute("SELECT * FROM active_claims").fetchall()
        assert json.loads(db.execute("SELECT payload FROM events WHERE id=?", (obs,)).fetchone()[0]) == raw
        assert db.execute("SELECT evidence FROM citations WHERE event=? ORDER BY evidence",
                          (claim,)).fetchall() == [(a,), (b,)]
        assert db.execute("SELECT version FROM events WHERE kind='analysis' ORDER BY id").fetchall() == [
            ("v1",), ("v2",)]
        for target in (obs, claim, corrected):
            with pytest.raises(ValueError):
                append(db, world, "withdrawal", "4", dict(reason="duplicate"), replaces=target)
        for refs in ([], [999], [claim]):
            with pytest.raises(ValueError):
                append(db, world, "claim", "1", text, citations=refs)
        with pytest.raises(ValueError):
            append(db, "other", "claim", "1", text, citations=[obs])
        for sql in ("DELETE FROM citations", "UPDATE events SET payload='changed'"):
            with pytest.raises(sqlite3.IntegrityError), db:
                db.execute(sql)
        assert db.execute("SELECT count(*) FROM events").fetchone() == (6,)
