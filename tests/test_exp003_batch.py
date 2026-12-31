"""Every batch here uses calibration worlds. The formal panel is never evaluated."""
from contextlib import closing
from hashlib import sha256
import json
import re
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from lab import exp003_batch as batch
from lab.exp003 import CALIBRATION, PANEL

ROOT = PANEL.parents[2]


@pytest.fixture
def rows(monkeypatch):
    pairs = [dict(pair=f"C{i}", rule=rule, seed=seed, scalar_check=i == 0)
             for i, (rule, seed) in enumerate(CALIBRATION[:2])]
    rows = batch.cases(pairs)
    monkeypatch.setattr(batch, "preflight", lambda: (rows, "test-design"))
    monkeypatch.setattr(batch, "lower_priority", lambda: None)
    monkeypatch.setattr(batch, "pressure", lambda folder: None)
    monkeypatch.setattr(batch, "END", 64)
    monkeypatch.setattr(batch, "CELL_STEPS", 8)
    # The test process may already be large or slow; budgets have their own tests.
    monkeypatch.setattr(batch, "peak_memory", lambda: 0)
    return rows


def query(folder, sql, *values):
    with closing(sqlite3.connect(folder / "ledger.db")) as db, db:
        return db.execute(sql, values).fetchall()


def count(folder, phase, status):
    return query(folder, "SELECT count(*) FROM attempts WHERE phase=? AND status=?",
                 phase, status)[0][0]


def test_stop_resume_and_verify(rows, tmp_path, monkeypatch):
    real, calls = batch.measure, []

    def interrupted(world, guard, *, end):
        calls.append(world)
        if len(calls) == 3:
            (tmp_path / "pause").touch()  # Seen by the guard inside the case.
        return real(world, guard, end=end)

    monkeypatch.setattr(batch, "measure", interrupted)
    with pytest.raises(batch.Stopped, match="Paused"):
        batch.run(tmp_path, "observe")
    assert (count(tmp_path, "observe", "done"), count(tmp_path, "observe", "stopped")) == (2, 1)
    assert query(tmp_path, "SELECT count(*) FROM observations") == [(2,)]
    with pytest.raises(batch.Stopped, match="Paused"):
        batch.run(tmp_path, "observe")
    assert len(calls) == 3
    (tmp_path / "pause").unlink()
    batch.run(tmp_path, "observe")
    batch.run(tmp_path, "observe")
    assert len(calls) == 7  # Six cases, one retried, none repeated after completion.
    assert calls[2] == calls[3]
    assert count(tmp_path, "observe", "done") == 6

    with closing(sqlite3.connect(tmp_path / "ledger.db")) as db:
        assert set(batch.outcomes(db, rows).values()) == {None}
    batch.run(tmp_path, "verify")
    reports = [json.loads(r) for r, in query(tmp_path, "SELECT report FROM checks ORDER BY key")]
    assert [r["frames"] for r in reports] == [65] * 6
    assert [r["cells"] for r in reports] == [8, 8, 8, 0, 0, 0]
    with closing(sqlite3.connect(tmp_path / "ledger.db")) as db:
        assert set(batch.outcomes(db, rows).values()) <= {True, False}


def test_killed_process_is_charged_and_retried(rows, tmp_path):
    batch.run(tmp_path, "observe")
    query(tmp_path, "UPDATE attempts SET status='running',cpu=NULL,elapsed=NULL WHERE key='C1-high'")
    query(tmp_path, "DELETE FROM observations WHERE key='C1-high'")
    batch.run(tmp_path, "observe")
    assert query(tmp_path, "SELECT cpu,elapsed FROM attempts WHERE status='lost'") == [
        (batch.CASE_CPU, batch.CASE_WALL)]
    assert count(tmp_path, "observe", "done") == 6


@pytest.mark.parametrize("name,value,message", [
    ("CPU_BUDGET", 0, "Time"), ("WALL_BUDGET", 0, "Time"), ("STORAGE", 0, "Storage"),
    ("CASE_CPU", 0, "Case"), ("MEMORY", 0, "Memory")])
def test_budgets(rows, tmp_path, monkeypatch, name, value, message):
    monkeypatch.setattr(batch, name, value)
    with pytest.raises(batch.Stopped, match=message):
        batch.run(tmp_path, "observe")
    assert query(tmp_path, "SELECT count(*) FROM observations") == [(0,)]


def test_earlier_cost_counts_after_restart(rows, tmp_path):
    batch.run(tmp_path, "observe")
    query(tmp_path, "UPDATE attempts SET cpu=? WHERE key='C0-low'", batch.CPU_BUDGET)
    with pytest.raises(batch.Stopped, match="Time"):
        batch.run(tmp_path, "verify")


def test_yields_under_pressure(rows, tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "pressure", lambda folder: "CPU")
    with pytest.raises(batch.Stopped, match="Yielded to CPU"):
        batch.run(tmp_path, "observe", patience=0, poll=0)
    assert count(tmp_path, "observe", "done") == 0


def test_mismatch_quarantines(rows, tmp_path):
    batch.run(tmp_path, "observe")
    before = query(tmp_path, "SELECT record FROM observations WHERE key='C0-low'")[0][0]
    record = json.loads(before)
    record["cycle"], record["repeated"] = dict(first_repeat=1, entry=0, period=1), True
    query(tmp_path, "UPDATE observations SET record=? WHERE key='C0-low'", json.dumps(record))
    with pytest.raises(ValueError, match="Cycle"):
        batch.run(tmp_path, "verify")
    # The evidence stays and neither phase can continue past it.
    assert query(tmp_path, "SELECT count(*) FROM observations") == [(6,)]
    for phase in ("observe", "verify"):
        with pytest.raises(RuntimeError, match="Quarantined after C0-low"):
            batch.run(tmp_path, phase)


def test_rejects_damage_other_design_and_second_writer(rows, tmp_path, monkeypatch):
    with batch.exclusive(tmp_path), pytest.raises(RuntimeError, match="Another batch"):
        batch.run(tmp_path, "observe")
    batch.run(tmp_path, "observe")
    monkeypatch.setattr(batch, "preflight", lambda: (rows, "changed"))
    with pytest.raises(ValueError, match="another design"):
        batch.run(tmp_path, "observe")
    monkeypatch.setattr(batch, "preflight", lambda: (rows, "test-design"))
    query(tmp_path, "UPDATE observations SET stream=x'FF' WHERE key='C0-low'")
    with pytest.raises(ValueError, match="Damaged"):
        batch.run(tmp_path, "verify")


def test_cell_reference_rejects_a_wrong_boundary(rows):
    from lab.exp002_verify import wrong_boundary
    from reference import universe_pilot as pilot

    row = rows[1]
    states = [batch.pilot_initial(row["seed"], row["cutoff"])]
    for _ in range(batch.CELL_STEPS):
        states.append(wrong_boundary(states[-1], pilot.lookup(row["rule"])))
    stream = b"".join(sha256(s.astype(np.uint8).tobytes()).digest() for s in states)
    with pytest.raises(ValueError, match="Cell mismatch"):
        batch.check_cells(row, stream, lambda: None)


def test_freeze_lists_every_loaded_source():
    files = batch.fingerprints(batch.DESIGN.read_bytes())
    code = ("import sys, lab.exp003_batch\n"
            "for n, m in list(sys.modules.items()):\n"
            "    if n.split('.')[0] in ('lab', 'reference') and getattr(m, '__file__', None):\n"
            "        print(m.__file__)")
    loaded = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.splitlines()
    names = {re.sub(r"\\", "/", str(p))[len(ROOT.as_posix()) + 1:] for p in loaded}
    assert names | {"docs/experiments/003-panel.json",
                    "reference/universe_observations.csv"} == set(files)
    for name, expected in files.items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == expected, name


def test_preflight_refuses_an_unfrozen_design(tmp_path, monkeypatch):
    draft = tmp_path / "003.md"
    draft.write_bytes(b"draft")
    monkeypatch.setattr(batch, "DESIGN", draft)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "version_info", (3, 11))
    with pytest.raises(ValueError, match="not frozen"):
        batch.preflight()
