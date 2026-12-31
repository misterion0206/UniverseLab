"""Calibration rules and synthetic tables only. No formal world is evaluated here."""
from contextlib import closing
import csv
from dataclasses import replace
import io
import json
from math import comb
import sqlite3

import pytest

from lab import batch, exp004, exp004_analysis as analysis

PANEL = exp004.cases()
CALIBRATION = json.loads((exp004.DOCS / "004-calibration.json").read_text(encoding="ascii"))


def test_panel_is_fresh_balanced_and_rebuilt():
    used = {r["rule"] for part in ("probe", "calibration") for r in CALIBRATION[part]}
    rules = {r["rule"] for r in PANEL}
    assert len(exp004.population()) == len({exp004.rule(*p) for p in exp004.population()}) == 133029
    assert len(PANEL) == 3456 and len(rules) == 288 and not rules & used
    assert len({r["seed"] for r in PANEL}) == len({r["key"] for r in PANEL}) == 3456
    assert sum(r["detailed"] for r in PANEL) == 864
    assert len({exp004.world(r).world_id for r in PANEL}) == 3456
    small, flat, base = (a * b * c for a, b, c in exp004.SHAPES.values())
    assert (small, flat, base) == (512, 4096, 4096)


def lines(detected, missing=()):
    out = []
    for r in PANEL:
        first = detected(r)
        line = dict.fromkeys(analysis.COLUMNS, "")
        line.update({k: str(r[k]) for k in ("key", "rule", "level", "seed")}, final_on="0",
                    status="missing" if r["key"] in missing else "done", actual_steps="1024", repeated="0",
                    frames="1025", scalar_steps="4" if r["detailed"] else "0")
        if first is not None:
            line.update(repeated="1", first_repeat=str(first), entry=str(first - 1), period="1")
        if r["detailed"]:
            line.update(dict.fromkeys(analysis.CONTROLS, "1"), birth_edge="same")
        out.append(line)
    return out


def number(row):
    return int(row["key"][1:4])


def test_every_verdict_can_be_reached():
    def verdicts(detected, **more):
        r = analysis.analyze(PANEL, lines(detected, **more))
        return r["primary"]["verdict"], *(r["secondary"][k]["verdict"] for k in ("count", "form"))

    def only(*levels, upto=48):
        return lambda r: 9 if r["level"] in levels and number(r) <= upto else None

    assert verdicts(only("small")) == ("supported", "supported", "supported")
    assert verdicts(only("small", "flat")) == ("supported", "undecided", "contradicted")
    assert verdicts(only("base", "flat")) == ("contradicted", "contradicted", "supported")
    assert verdicts(only("small", upto=7))[0] == "undecided"  # Seven to zero is p = 0.016.
    assert verdicts(only("small", upto=8))[0] == "supported"
    assert verdicts(lambda r: None) == ("undecided", "undecided", "supported")
    assert verdicts(only("small"), missing={"R001-S1-small"}) == (
        "not_computed", "not_computed", "supported")


def test_missing_and_damaged_rows():
    table = lines(lambda r: 300 if r["level"] == "small" else None, missing={"R001-S1-base"})
    result = analysis.analyze(PANEL, table)
    assert result["missing"] == 1 and result["descriptive"]["detected"]["small"] == 1152
    assert result["descriptive"]["windows"][256]["count"] == 0
    assert result["controls"]["told_apart"]["birth_edge"] == 0
    assert result["controls"]["told_apart"]["birth_at_4"] == result["controls"]["cases"]
    good = lines(lambda r: 9)
    for change in (dict(frames="1024"), dict(scalar_steps="3"), dict(entry=""), dict(period="2"),
                   dict(seed="1"), dict(level="flat"), dict(first_repeat="2000"), dict(key="R999"),
                   dict(first_repeat="", entry="", period=""), dict(repeated="0"), dict(repeated="")):
        with pytest.raises(ValueError):
            analysis.analyze(PANEL, [{**good[0], **change}, *good[1:]])
    with pytest.raises(ValueError):
        analysis.analyze(PANEL, [good[0], *good])
    at = next(i for i, r in enumerate(PANEL) if r["detailed"])
    for value in ("65", "-1", "error", ""):
        with pytest.raises(ValueError):
            analysis.analyze(PANEL, [*good[:at], {**good[at], "birth_edge": value}, *good[at + 1:]])


def test_many_small_gains_cannot_hide_a_few_large_losses():
    """The sign test alone would support an increase although the average falls."""
    def detected(row):
        position, rule = int(row["key"][6]), number(row)
        wins = rule <= 19 and row["level"] == "small" and position == 1
        return 9 if wins or 20 <= rule <= 24 and row["level"] != "small" else None

    primary = analysis.analyze(PANEL, lines(detected))["primary"]
    assert primary["sign_p"] < 0.01 and primary["positive"] == 19 and primary["mean"] < 0
    assert primary["verdict"] == "undecided"


def test_equivalence_error_is_bounded_for_sparse_differences():
    """Exact chance of a false claim when the true mean sits on the margin."""
    rules = exp004.RULES
    for size in (0.25, 0.5, 0.75, 1.0):
        share, false = analysis.MARGIN / size, 0
        for k in range(rules + 1):
            if analysis.below([size] * k + [0] * (rules - k), analysis.MARGIN) <= 0.025:
                false += comb(rules, k) * share**k * (1 - share)**(rules - k)
        assert false <= 0.025
    assert analysis.below([0] * rules, analysis.MARGIN) < 0.025  # Not vacuous.


@pytest.mark.parametrize("p,n,expected", [(0, 0, 1), (8, 0, 2 / 256), (1, 1, 1), (3, 1, 0.625)])
def test_sign_test(p, n, expected):
    assert analysis.sign_p(p, n) == analysis.sign_p(n, p) == expected


@pytest.fixture
def short(monkeypatch):
    monkeypatch.setattr(exp004, "END", 64)
    monkeypatch.setattr(analysis, "END", 64)


ROWS = [dict(key=f"C{i}-{level}", rule=CALIBRATION["calibration"][i]["rule"], level=level,
             seed=70 + i, detailed=i == 0) for i in range(2) for level in exp004.SHAPES]


def test_calibration_batch_to_table(tmp_path, monkeypatch, short):
    monkeypatch.setattr(batch, "preflight", lambda e: (e.cases(), "test"))
    monkeypatch.setattr(batch, "design_digest", lambda e: "test")
    for name, value in (("lower_priority", None), ("pressure", None), ("peak_memory", 0)):
        monkeypatch.setattr(batch, name, lambda *a, v=value: v)
    monkeypatch.setattr(batch, "SETTLE", 0)
    experiment = replace(exp004.EXPERIMENT, cases=lambda: ROWS)
    batch.run(experiment, tmp_path, "observe")
    batch.run(experiment, tmp_path, "verify")
    output = io.StringIO()
    with batch.connect(tmp_path) as db:
        analysis.export(db, experiment, output)
        totals = batch.summary(db)
    table = list(csv.DictReader(io.StringIO(output.getvalue())))
    assert [r["status"] for r in table] == ["done"] * 6
    assert not totals["unfinished"]
    assert {(u["phase"], u["status"], u["attempts"]) for u in totals["use"]} == {
        ("setup", "overhead", 2), ("observe", "done", 6), ("verify", "done", 6)}
    results = analysis.read(ROWS, table)
    assert all(r["controls"]["other_start"] == "0" for k, r in results.items() if k[:2] == "C0")


def test_controls_go_through_the_formal_verifier(short, monkeypatch):
    """If the verifier stopped comparing states, the controls must notice."""
    row = ROWS[2]
    record, stream = exp004.observe(row, lambda: None)
    assert exp004.controls(row, record, stream, lambda: None)["other_start"] == 0

    shape = exp004.SHAPES[row["level"]]
    right = list(exp004.replay(exp004.ref.initial(row["seed"], exp004.LEGACY_CUTOFF, shape),
                               exp004.around(shape), *exp004.counts(row["rule"]), 64))
    for steps in (10, 65):  # Identical states are never a rejection, even over the whole run.
        assert exp004.rejection(right[:steps], record, stream, lambda: None) is None
    assert exp004.rejection([*right[:64], 1 - right[64]], record, stream, lambda: None) == 64

    def blind(states, *rest):
        list(states)
        raise ValueError("Independent replay is incomplete")

    monkeypatch.setattr(exp004.trace, "verify", blind)
    with pytest.raises(ValueError, match="disagrees"):
        exp004.controls(row, record, stream, lambda: None)


def test_wrong_evidence_is_refused(short):
    row = ROWS[2]
    record, stream = exp004.observe(row, lambda: None)
    exp004.check(row, record, stream)
    assert exp004.verify(row, record, stream, lambda: None)["frames"] == 65
    for other in (dict(row, seed=row["seed"] + 1), dict(row, level="flat"),
                  dict(row, rule="3D:B4/S")):
        with pytest.raises(ValueError):
            exp004.check(other, record, stream)
        with pytest.raises(ValueError):
            exp004.verify(other, record, stream, lambda: None)
    planted = dict(record, repeated=not record["repeated"],
                   cycle=None if record["cycle"] else dict(first_repeat=9, entry=2, period=7))
    with pytest.raises(ValueError):
        exp004.verify(row, planted, stream, lambda: None)
