"""Calibration settings and synthetic tables only. No formal world is evaluated here."""
import ast
import csv
from dataclasses import replace
from functools import lru_cache
import io
import json

import numpy as np
import pytest

from lab import batch, exp005, exp005_analysis as analysis

PANEL = exp005.cases()
ROWS = exp005.calibration()[1][:4]
CALIBRATION = json.loads((exp005.DOCS / "005-calibration.json").read_text(encoding="ascii"))["cases"]


def settings(rows):
    return {(r["feed"], r["kill"]) for r in rows}


def test_panel_is_fresh_balanced_and_rebuilt():
    assert len(PANEL) == 256 and len(settings(PANEL)) == 64
    assert len(settings(CALIBRATION)) == 32 and not settings(PANEL) & settings(CALIBRATION)
    assert {(r["key"], r["seed"]) for r in CALIBRATION} == {
        (r["key"], r["seed"]) for r in exp005.calibration()[1]}
    assert len({r["seed"] for r in PANEL + CALIBRATION}) == 256 + 128
    assert sum(r["detailed"] for r in PANEL) == 128
    assert len({exp005.world(r, n).world_id for r in PANEL for n in exp005.SUBSTEPS}) == 512
    for row in PANEL:  # The offset really is measured from the saddle-node line.
        feed = row["feed"] / 1e6
        assert abs(feed**0.5 / 2 - feed + row["offset"] / 1e6 - row["kill"] / 1e6) < 1.01e-6


REBUILD = analysis.start_spread


@lru_cache(maxsize=None)
def start(seed, level):
    return REBUILD(dict(seed=seed, level=level))


@pytest.fixture(autouse=True)
def once(monkeypatch):
    """The rebuilt start is slow and never changes, so the tests keep it."""
    monkeypatch.setattr(analysis, "start_spread", lambda row: start(row["seed"], row["level"]))


def lines(structured, missing=(), **change):
    """structured(row, run) says whether a case keeps structure in that run."""
    out = []
    for r in PANEL:
        line = dict.fromkeys(analysis.COLUMNS, "")
        line.update({k: str(r[k]) for k in analysis.PANEL_COLUMNS}, actual_steps="1024",
                    status="missing" if r["key"] in missing else "done", halving_gap="1e-05",
                    reference_gap="1e-07", stream_sha256="a" * 64, peak_bytes="9",
                    **dict.fromkeys(("observe_attempts", "verify_attempts"), "1"),
                    **dict.fromkeys(("observe_cpu_s", "verify_cpu_s", "elapsed_s"), "0.5"))
        line.update(zip(("step_world", "half_world"),
                        (exp005.world(r, n).world_id for n in exp005.SUBSTEPS)))
        kept = {run: structured(r, run) for run in analysis.RUNS}
        line.update({name: "0.1" if kept[name[:4]] else "0.0" for name in analysis.SPREADS},
                    reference_spread="0.1" if kept["half"] else "0.0")
        line.update({f"{run}_spread_0": repr(start(r["seed"], r["level"])) for run in analysis.RUNS})
        if kept["step"] != kept["half"]:  # Only a diverged case can change class this much.
            line.update(halving_gap="0.5", split_tick="900")
        if r["detailed"]:
            line.update(dict.fromkeys(analysis.CONTROLS, "0.5"), kill_plus="0.0001")
        if line["status"] == "missing":
            line.update(dict.fromkeys(analysis.EVIDENCE, ""))
        out.append({**line, **change})
    return out


def only(level, upto=20, runs=analysis.RUNS):
    return lambda r, run: r["level"] == level and r["set"] <= upto and run in runs


def test_every_verdict_can_be_reached():
    def verdict(structured, **more):
        return analysis.analyze(PANEL, lines(structured, **more))["verdict"]

    assert verdict(only("coarse")) == "supported"
    assert verdict(only("fine")) == "contradicted"
    assert verdict(only("coarse", 7)) == "undecided"  # Seven to zero is p = 0.016.
    assert verdict(only("coarse", 8)) == "supported"
    assert verdict(lambda r, run: True) == "undecided"
    # One run passing alone is no evidence about the method. Opposite directions are.
    assert verdict(only("coarse", runs=("step",))) == "undecided"
    assert verdict(only("coarse", runs=("half",))) == "undecided"
    assert verdict(lambda r, run: r["level"] == ("coarse" if run == "step" else "fine")
                   and r["set"] <= 20) == "depends_on_time_step"
    near = analysis.analyze(PANEL, lines(lambda r, run: r["level"] == "coarse"
                                         and r["set"] <= (8 if run == "step" else 7)))
    assert (near["verdict"], near["steps_agree"]) == ("undecided", False)
    assert verdict(only("coarse"), missing={"P001-S1-fine"}) == "not_computed"


def test_counts_of_numerical_trouble_and_controls():
    result = analysis.analyze(PANEL, lines(only("coarse", runs=("step",))))
    assert result["numerics"]["class_changed_by_halving"] == 40
    assert result["numerics"]["class_changed_by_reference"] == 0
    assert result["controls"] == dict(cases=128, told_apart=dict(
        open_boundary=128, kill_plus=0, other_start=128))
    split = analysis.analyze(PANEL, lines(only("coarse"), halving_gap="0.5", split_tick="900",
                                          reference_gap="0.4", reference_spread="0.0"))
    assert split["numerics"]["beyond_tolerance"] == 256 and split["verdict"] == "supported"
    assert split["numerics"]["class_changed_by_reference"] == 40


def test_damaged_tables_are_refused():
    good = lines(only("coarse"))
    for change in (dict(seed="1"), dict(level="medium"), dict(key="P999"), dict(actual_steps="1023"),
                   dict(split_tick="3"), dict(halving_gap="0.5"), dict(halving_gap="nan"),
                   dict(reference_gap="0.5"), dict(step_world=good[1]["step_world"]),
                   dict(step_spread_1024=""), dict(half_spread_1024="-1"), dict(kill="1"),
                   dict(step_spread_1024="1e9"), dict(step_spread_0="0"), dict(stream_sha256="x"),
                   dict(half_spread_64="0.3"), dict(reference_spread="0.4"), dict(status="banana"),
                   dict(observe_attempts="0"), dict(observe_attempts="-5"), dict(observe_cpu_s="-1"),
                   dict(elapsed_s="nan"), dict(peak_bytes="abc"), dict(status="missing"),
                   dict(halving_gap="0.5", split_tick="-7"), dict(halving_gap="0.5", split_tick="1025"),
                   dict(open_boundary="" if PANEL[0]["detailed"] else "1")):
        with pytest.raises(ValueError):
            analysis.analyze(PANEL, [{**good[0], **change}, *good[1:]])
    with pytest.raises(ValueError):
        analysis.analyze(PANEL, [good[0], *good])
    assert analysis.analyze(PANEL, good[1:])["missing"] == 1


def test_design_lists_every_project_file_it_runs():
    """Follow the imports, so a later edit to a helper cannot slip past the freeze."""
    root, seen, todo = exp005.DOCS.parents[1], set(), ["lab/exp005.py", "lab/exp005_analysis.py"]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in ast.walk(ast.parse((root / name).read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                base = "lab" if node.level else (node.module or "").split(".")[0]
                inner = (node.module or "") if node.level else ".".join((node.module or "").split(".")[1:])
                names = [inner] if inner else [a.name for a in node.names]
                todo += [f"{base}/{n}.py" for n in names if (root / base / f"{n}.py").is_file()]
    assert seen <= set(exp005.EXPERIMENT.required)


@pytest.fixture
def short(monkeypatch):
    ticks = (0, 16, 32)
    monkeypatch.setattr(exp005, "END", 32)
    monkeypatch.setattr(exp005, "SNAPSHOTS", ticks)
    spreads = [f"{run}_spread_{tick}" for run in analysis.RUNS for tick in ticks]
    at = analysis.COLUMNS.index(analysis.SPREADS[0])
    rest = analysis.COLUMNS[at + len(analysis.SPREADS):]
    for name, value in dict(END=32, SNAPSHOTS=ticks, SPREADS=spreads,
                            COLUMNS=(*analysis.COLUMNS[:at], *spreads, *rest)).items():
        monkeypatch.setattr(analysis, name, value)


def test_calibration_batch_to_table(tmp_path, monkeypatch, short):
    monkeypatch.setattr(batch, "preflight", lambda e: (e.cases(), "test"))
    monkeypatch.setattr(batch, "design_digest", lambda e: "test")
    for name, value in (("lower_priority", None), ("pressure", None), ("peak_memory", 1)):
        monkeypatch.setattr(batch, name, lambda *a, v=value: v)
    monkeypatch.setattr(batch, "SETTLE", 0)
    experiment = replace(exp005.EXPERIMENT, cases=lambda: ROWS)
    batch.run(experiment, tmp_path, "observe")
    batch.run(experiment, tmp_path, "verify")
    output = io.StringIO()
    with batch.connect(tmp_path) as db:
        analysis.export(db, experiment, output)
    results = analysis.read(ROWS, csv.DictReader(io.StringIO(output.getvalue())))
    for row in ROWS:
        result = results[row["key"]]
        assert 0 < result["gap"] < 1e-3 and result["reference"] < 1e-5
        # Structure is read from the raw state, not from a rounded picture.
        assert abs(result["step"][32] - result["reference_spread"]) < 1e-3
        assert bool(result["controls"]) == row["detailed"]
        assert not row["detailed"] or min(result["controls"].values()) > 1e-3


def test_wrong_evidence_is_refused(short):
    row = dict(ROWS[0], detailed=False)
    record, stream = exp005.observe(row, lambda: None)
    exp005.check(row, record, stream)
    report = exp005.verify(row, record, stream, lambda: None)
    assert len(report["reference_gaps"]) == 3
    for other in (dict(row, seed=row["seed"] + 1), dict(row, level="fine"),
                  dict(row, kill=row["kill"] + 1000)):
        with pytest.raises(ValueError):
            exp005.check(other, record, stream)
        with pytest.raises(ValueError):
            exp005.verify(other, record, stream, lambda: None)
    frames = np.frombuffer(stream, dtype="<f8").copy()
    frames[-1] += 0.01
    for change, data in ((dict(split_tick=5), stream), (dict(halving_gap=0.0), stream),
                         (dict(spread=[[0.0] * 3] * 2), stream), ({}, frames.tobytes()),
                         ({}, stream[:-8]), (dict(actual_steps=31), stream)):
        with pytest.raises(ValueError):
            exp005.check(row, {**record, **change}, data)
    with pytest.raises(ValueError):  # A changed last frame is caught by the other solver too.
        exp005.verify(row, record, frames.tobytes(), lambda: None)
