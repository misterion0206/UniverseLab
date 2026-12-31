"""Synthetic tables and calibration worlds only."""
from contextlib import closing
import csv
import io
import json
from pathlib import Path
import sqlite3

import pytest

from lab import exp003_batch as batch
from lab.exp003 import CALIBRATION, CUTOFFS, END
from lab.exp003_analysis import analyze
from lab.exp003_export import export

PAIRS = [dict(pair=f"{r}{s}", rule=r, seed=s, scalar_check=s == 1) for r in "abc" for s in (1, 2, 3)]


def line(pair, level, first=None, period=1, final_on=5, status="done"):
    row = dict(pair=pair["pair"], level=level, status=status, actual_steps=str(END),
               frames=str(END + 1), cells="64" if pair["scalar_check"] else "0",
               final_on=str(final_on), first_repeat="", entry="", period="")
    if first is not None:
        row.update(first_repeat=str(first), entry=str(first - period), period=str(period))
    return row


def table(detected):
    return [line(p, level, detected.get((p["pair"], level))) for p in PAIRS for level in CUTOFFS]


def test_analysis_counts_and_windows():
    result = analyze(PAIRS, table({("a1", "low"): 300, ("b2", "low"): 20, ("c3", "low"): 1000,
                                   ("a1", "base"): 40, ("a2", "high"): 64}))
    assert result["missing"] == 0 and result["detected"] == dict(low=3, base=1, high=1)
    assert result["primary"]["mean"] == 2 / 3 and result["primary"]["supported"]
    assert result["secondary"]["mean"] == 0 and not result["secondary"]["supported"]
    explore = result["exploratory"]
    assert explore["discordance"]["low"] == dict(both=1, only_level=2, only_base=0, neither=6)
    assert explore["windows"][256]["detected"] == dict(low=1, base=1, high=1)
    assert explore["windows"][256]["mean"]["low"] == 0
    assert explore["end_state"]["low"] == dict(fixed_nonempty=3, not_detected=6)
    assert explore["leave_one_out"]["primary"] == dict(rule=[0.5, 1.0], seed=[1 / 3, 2 / 3])


def test_missing_is_never_negative():
    rows = table({("a1", "low"): 300, ("b2", "low"): 20, ("c3", "low"): 1000})
    rows[0]["status"] = "missing"
    for broken in (rows, rows[1:]):
        result = analyze(PAIRS, broken)
        assert result["missing"] == 1 and result["primary"]["missing"] == ["a1"]
        assert result["primary"]["mean"] is result["primary"]["supported"] is None
        assert result["secondary"]["complete"]  # Only the affected contrast is withheld.


@pytest.mark.parametrize("change", [
    dict(frames="1024"), dict(cells="0"), dict(actual_steps="512"), dict(first_repeat="9"),
    dict(first_repeat="9", entry="3", period="5"), dict(first_repeat="1025", entry="1", period="1024"),
    dict(pair="z9")])
def test_rejects_invalid_rows(change):
    rows = table({})
    rows[0].update(change)
    with pytest.raises(ValueError):
        analyze(PAIRS, rows)


def test_duplicate_is_not_a_new_sample():
    rows = table({})
    with pytest.raises(ValueError, match="duplicate"):
        analyze(PAIRS, rows + rows[:1])


def test_export_matches_ledger(tmp_path, monkeypatch):
    pairs = [dict(pair="C0", rule=CALIBRATION[3][0], seed=CALIBRATION[3][1], scalar_check=True)]
    rows = batch.cases(pairs)
    monkeypatch.setattr(batch, "preflight", lambda: (rows, "test-design"))
    monkeypatch.setattr(batch, "lower_priority", lambda: None)
    monkeypatch.setattr(batch, "pressure", lambda folder: None)
    monkeypatch.setattr(batch, "peak_memory", lambda: 0)

    def public():
        with closing(sqlite3.connect(tmp_path / "ledger.db")) as db:
            out = io.StringIO()
            export(db, rows, "test-design", out)
            return list(csv.DictReader(io.StringIO(out.getvalue()))), batch.outcomes(db, rows)

    batch.run(tmp_path, "observe")
    assert {row["status"] for row in public()[0]} == {"missing"}
    batch.run(tmp_path, "verify")
    lines, truth = public()
    result = analyze(pairs, lines)
    assert result["missing"] == 0
    assert result["detected"] == {level: int(truth["C0", level]) for level in CUTOFFS}
    assert [row["first_repeat"] for row in lines] == ["77", "14", "11"]  # Known calibration.
    with closing(sqlite3.connect(tmp_path / "ledger.db")) as db, db:
        db.execute("UPDATE attempts SET status='failed' WHERE phase='verify' AND key='C0-low'")
    with pytest.raises(ValueError, match="Unreconciled"):
        public()


def test_published_files_agree():
    root = Path(__file__).resolve().parents[1] / "docs/experiments"
    load = lambda name: json.loads((root / name).read_text(encoding="utf-8"))
    pairs = load("003-panel.json")["pairs"]
    with (root / "003-results.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    result = analyze(pairs, rows)
    assert json.loads(json.dumps(result)) == load("003-analysis.json")
    assert len(rows) == len({row["world"] for row in rows}) == 768
    changed = [rule for rule, gain in result["primary"]["by_rule"].items() if gain]
    assert changed == ["B34578/S0578", "B347/S456"]
    cases = load("003-controls.json")["cases"]
    assert set(cases) == {f"{p['pair']}-{level}" for p in pairs if p["scalar_check"] for level in CUTOFFS}
    assert all(c["right_law"] is None and c["other_density"] == 0 for c in cases.values())
    # This start has no cell that depends on the wrap, so it cannot tell the borders apart.
    assert [k for k, c in cases.items() if c["dead_border"] != 1] == ["R07-S1-low"]
