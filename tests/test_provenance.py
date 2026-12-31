from contextlib import closing
import sqlite3

import pytest

from lab.provenance import PURPOSES, initialize, lookup, register
from lab.world_spec import WorldSpec


def test_purpose_and_provenance(tmp_path):
    path = tmp_path / "metadata.db"
    meta = dict(source="fixture", version="1", rights="internal-test")
    with closing(sqlite3.connect(path)) as db, db:
        initialize(db)
        for purpose in PURPOSES:
            register(db, purpose, purpose.encode(), purpose, **meta)
        register(db, "repeat", b"exploration", "exploration", **meta)
        register(db, "unknown", b"unverified", "exploration", source="unknown")
        # A known control relabelled as exploration must still be excluded.
        control = WorldSpec("B258/S01234567", 33).to_bytes()
        register(db, "alias", control, "exploration", **meta)
        register(db, "known", control, "calibration", **meta)
    with closing(sqlite3.connect(path)) as db:
        for purpose in PURPOSES:
            info = lookup(db, purpose)
            assert info["purpose"] == purpose
            assert all(info[k] == v for k, v in meta.items())
        assert lookup(db, "unknown")["quarantine"] == "source,version,rights"
        assert db.execute("SELECT representative FROM discovery_candidates").fetchall() == [
            ("exploration",)]
        with pytest.raises(ValueError), db:
            register(db, "known", control, "exploration", **meta)
        with pytest.raises(ValueError):
            register(db, "new", control, "other")
        with pytest.raises(KeyError):
            lookup(db, "absent")
