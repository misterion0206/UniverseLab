"""Restore isolated, quiescent v1 samples without repairing historical gaps."""
from contextlib import closing
import shutil
import sqlite3

import pytest

from lab import store
from lab.engine import World, replay
from legacy_samples import DB, backup, hashes, inventory, legacy_source, readonly, restore_backup


def contents(root):
    with readonly(root) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        schema = db.execute("SELECT type,name,sql FROM sqlite_master ORDER BY name").fetchall()
        rows = db.execute("SELECT * FROM jobs ORDER BY id").fetchall()
        return schema, rows, list(inventory(db, root))


@pytest.mark.parametrize("empty", [True, False], ids=["empty", "mixed"])
def test_restore_committed_only(tmp_path, empty):
    archive, target = tmp_path / "backup", tmp_path / "restored"
    with legacy_source(tmp_path / "source", empty=empty) as root:
        expected = contents(root)
        backup(root, archive)
        saved = hashes(archive)
        jobs = restore_backup(archive, target)
        assert contents(target) == contents(root) == expected
        assert jobs == expected[2]
        assert hashes(archive) == saved
        assert {p.name for p in target.glob("*.bin")} == (
            set() if empty else {"1-64.bin", "5-256.bin", "7-32.bin"})
        assert not list(target.glob("*.tmp"))
        if empty:
            assert not jobs and not expected[1]
            return

        assert [(j["id"], j["tick"], j["status"]) for j in jobs] == [
            (1, 64, "retained"), (2, 32, "missing"), (3, 256, "not-retained"),
            (4, 256, "not-retained"), (5, 256, "retained"), (6, 0, "not-started"),
            (7, 32, "unsupported"),
        ]
        assert (target / "7-32.bin").read_bytes() == b"opaque checkpoint"
        with readonly(target) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM jobs WHERE engine='1' AND tick>0").fetchall()
            assert len(rows) == 5
            for row in rows:
                world = World(row["rule"], row["seed"])
                raw = list(replay(world, row["tick"]))[-1].tobytes()
                assert store.fingerprint(row, row["tick"], raw) == row["digest"]
                path = target / f"{row['id']}-{row['tick']}.bin"
                if path.exists():
                    assert path.read_bytes() == (root / path.name).read_bytes() == raw
        # Exercise the restored trigger only on the disposable copy.
        with closing(sqlite3.connect(target / DB)) as db:
            with pytest.raises(sqlite3.IntegrityError, match="Immutable world"):
                db.execute("UPDATE jobs SET seed=8 WHERE id=1")


def test_restore_refuses_overwrite_and_damaged_backup(tmp_path):
    archive, target = tmp_path / "backup", tmp_path / "restored"
    with legacy_source(tmp_path / "source") as root:
        backup(root, archive)
        with pytest.raises(FileExistsError):
            restore_backup(archive, root)
        for name in ("1-64.bin", DB):
            damaged = tmp_path / ("bad-" + name)
            shutil.copytree(archive, damaged)
            path = damaged / name
            if name == DB:
                path.write_bytes(b"truncated")
            else:
                path.unlink()
            with pytest.raises(ValueError, match="contents changed"):
                restore_backup(damaged, target)
            assert not target.exists()
