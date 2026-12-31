from contextlib import closing
import sqlite3

import pytest

from lab import store
from lab.engine import World, replay
from lab.legacy_index import index_backup
from lab.world_spec import WorldSpec
from legacy_samples import DB, backup, hashes, legacy_source, restore_backup


@pytest.mark.parametrize("empty", [False, True])
def test_repeated_index_and_rollback(tmp_path, empty):
    archive, root, index = tmp_path / "archive", tmp_path / "copy", tmp_path / "index.db"
    with legacy_source(tmp_path / "src", empty=empty) as src:
        backup(src, archive)
    restore_backup(archive, root)
    before = hashes(root)
    for _ in range(2):
        assert index_backup(root, index) == ((0, 0) if empty else (6, 1))
        with closing(sqlite3.connect(index)) as db:
            assert db.execute("SELECT count(*) FROM worlds").fetchone()[0] == (0 if empty else 6)
            if not empty:
                assert db.execute("SELECT engine,world,reason FROM legacy WHERE job=7").fetchone() == (
                    "unknown", None, "Unsupported legacy engine version: 'unknown'")
                for key, payload in db.execute("SELECT id,spec FROM worlds"):
                    assert WorldSpec.from_bytes(payload).world_id == key
    # A read-only SQLite connection may leave empty WAL/lock files.
    assert {name: hashes(root)[name] for name in before} == before
    index.rename(tmp_path / "offline")
    with closing(store.connect(root)) as db:
        assert store.chunk(db, root) == (not empty)
        if not empty:
            assert (root / "1-96.bin").read_bytes() == list(replay(World("B3/S23", 1), 96))[-1].tobytes()


def test_pending_duplicates_and_conflict(tmp_path):
    root, index = tmp_path / "copy", tmp_path / "index.db"
    with closing(store.connect(root)) as db, db:
        db.executemany("INSERT INTO jobs(rule,seed,engine) VALUES(?,1,'1')",
                       [("bad",), ("B3/S23",), ("B3/S23",)])
    with pytest.raises(ValueError):
        index_backup(root, root / DB)
    assert index_backup(root, index) == (2, 1)
    with closing(sqlite3.connect(index)) as db:
        assert db.execute("SELECT count(*) FROM worlds").fetchone() == (1,)
        assert db.execute("SELECT rule FROM legacy WHERE reason IS NOT NULL").fetchone() == ("bad",)
        db.execute("UPDATE worlds SET spec=x'00'")
        db.commit()
    with pytest.raises(ValueError, match="Conflicting"):
        index_backup(root, index)
