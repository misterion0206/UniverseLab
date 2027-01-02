"""Calibration settings and synthetic tables only. No formal world is evaluated here."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from lab import exp005, exp005_analysis
from reference import exp005_recheck as recheck
from reference.exp005_recheck import (CONTROLS, END, IDENTITY, MEASURED, RK4, RUNS, SNAPSHOTS, Solver,
                                      analyse, compare, differ, simulate)

CASES = json.loads((recheck.DOCS / "005-calibration.json").read_text(encoding="ascii"))["cases"]
MINE = [case for case in CASES if case["set"] == 6 and case["detailed"]]  # Only coarse keeps structure.


def measured(case):
    """Columns of one calibration case. Cases without a reference run take the halved step."""
    report = case.get("report") or dict(reference_gaps=[0.0], reference_spread=case["spread"][1][-1],
                                        controls=dict.fromkeys(CONTROLS, .5 if case["detailed"] else ""))
    return dict(actual_steps=END, halving_gap=case["halving_gap"], split_tick=case["split_tick"] or "",
                reference_gap=max(report["reference_gaps"]), reference_spread=report["reference_spread"],
                **{f"{run}_spread_{t}": v for run, values in zip(RUNS, case["spread"])
                   for t, v in zip(SNAPSHOTS, values)},
                **(report["controls"] or dict.fromkeys(CONTROLS, "")))


def table(cases, own):
    """The public form of these results, with the columns that the program does not compare."""
    rows = []
    for case in cases:
        line = dict.fromkeys(exp005_analysis.COLUMNS, "1") | {c: str(case[c]) for c in ("key", *IDENTITY)}
        line |= dict(status="done", stream_sha256="a" * 64)
        line |= {name: exp005.world(case, n).world_id for name, n in zip(("step_world", "half_world"), (4, 8))}
        rows.append(line | {name: str(value) for name, value in own[case["key"]].items()})
    return rows


OWN = {case["key"]: measured(case) for case in CASES}
ROWS = table(CASES, OWN)


def published(rows):
    return json.loads(json.dumps(exp005_analysis.analyze(CASES, rows)))


@pytest.mark.parametrize("wrap", (True, False))
def test_one_step_matches_a_plain_loop(wrap):
    case, n = MINE[1], recheck.SIDE
    du, dv, feed, kill = .16, .08, case["feed"] / 1e6, case["kill"] / 1e6

    def slope(u, v):
        out = np.empty((2, n, n))
        for y in range(n):
            for x in range(n):
                near = [(j % n, i % n) if wrap or (0 <= j < n and 0 <= i < n) else (y, x)
                        for j, i in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1))]
                made = u[y][x] * v[y][x] ** 2
                flow = [sum(s[j][i] for j, i in near) - 4 * s[y][x] for s in (u, v)]
                out[0, y, x] = du * flow[0] - made + feed * (1 - u[y][x])
                out[1, y, x] = dv * flow[1] + made - (feed + kill) * v[y][x]
        return out

    state = exp005.world(case, 4).initial()
    solver = Solver([case], RK4, 1, wrap)
    assert np.array_equal(solver.state[1, ..., 0], state[1])
    assert np.array_equal(solver.state[0, ..., 0], 1 - state[0])
    a = slope(*state.tolist())
    b = slope(*(state + a / 2).tolist())
    c = slope(*(state + b / 2).tolist())
    d = slope(*(state + c).tolist())
    state += (a + 2 * b + 2 * c + d) / 6
    solver.tick()
    assert abs(np.stack((1 - solver.state[0], solver.state[1]))[..., 0] - state).max() < 1e-13


def test_full_run_agrees_with_calibration_and_every_changed_cell_is_found():
    own, public = simulate(MINE), table(MINE, OWN)
    assert compare(MINE, public, own) == []
    assert own[MINE[0]["key"]]["step_spread_1024"] > .04 > own[MINE[1]["key"]]["step_spread_1024"]
    for column in ("status", *IDENTITY, *MEASURED):
        for change in ("", "nan", "0.25"):
            changed = [dict(row) for row in public]
            if changed[1][column] == change:
                continue
            changed[1][column] = change
            assert [line.split()[1] for line in compare(MINE, changed, own)] == [column]
    near = [public[0] | {"half_spread_64": str(OWN[MINE[0]["key"]]["half_spread_64"] + 2e-8)}, public[1]]
    assert len(compare(MINE, near, own)) == 1
    assert compare(MINE, public[1:], own) and compare(MINE, public + public[:1], own)
    assert compare(MINE, public + [public[0] | {"key": "P999-S1-fine"}], own)


def test_changed_equation_or_parameter_is_found_within_16_ticks(monkeypatch):
    def found(cases=MINE, **change):
        return sum(not recheck.agree(str(OWN[key][f"{run}_spread_16"]), row[f"{run}_spread_16"])
                   for key, row in simulate(cases, 16, **change).items() for run in ("step", "half"))
    assert found() == 0
    assert found(wrap=False) == found(kill=1) == 4
    for column in ("feed", "seed"):
        assert found([case | {column: case[column] + 1} for case in MINE]) == 4
    assert found([case | {"level": "coarse"} for case in MINE]) == 2     # The fine case only.
    monkeypatch.setattr(recheck, "RUNS", dict(step=8, half=4))
    assert found() == 4                                                  # Swapped step sizes.


def test_analysis_matches_the_registered_program_and_a_changed_one_is_found():
    mine, public = analyse(CASES, OWN), published(ROWS)
    assert differ(mine, public) == []
    # The numbers that the design page prints for the calibration.
    assert [mine["primary"][k] for k in ("settings", "positive", "negative")] == [32, 9, 1]
    assert round(mine["primary"]["mean"], 2) == .17 and mine["halved"] == mine["primary"]
    assert mine["numerics"]["class_changed_by_halving"] == 0
    assert mine["controls"]["told_apart"] == dict.fromkeys(CONTROLS, 64)
    public["verdict"] = "contradicted"
    public["halved"]["positive"] += 1
    public["numerics"]["largest_halving_gap"] += 1e-6
    del public["descriptive"]["tick_256"]
    public["descriptive"]["structured"]["medium"] = 0
    assert len(differ(mine, public)) == 5


def test_verdicts_and_missing_cases_follow_the_design():
    def verdict(level, upto=20, runs=RUNS):
        own = {}
        for case in CASES:
            row = own[case["key"]] = dict(OWN[case["key"]], halving_gap=.5, split_tick=900, reference_gap=.5)
            for run in RUNS:
                kept = case["set"] <= upto and run in runs and case["level"] == (
                    level if isinstance(level, str) else level[run])
                row |= {f"{run}_spread_{t}": .1 if kept else 0. for t in SNAPSHOTS[1:]}
        mine = analyse(CASES, own)
        assert differ(mine, published(table(CASES, own))) == []
        return mine["verdict"], mine["steps_agree"]
    assert verdict("coarse", 8) == ("supported", True)
    assert verdict("coarse", 7) == ("undecided", True)
    assert verdict("fine") == ("contradicted", True)
    assert verdict("coarse", runs=("half",)) == ("undecided", False)
    assert verdict(dict(step="coarse", half="fine")) == ("depends_on_time_step", False)

    blank = ROWS[3] | dict.fromkeys(exp005_analysis.EVIDENCE, "") | {"status": "missing"}
    rows, own = [*ROWS[:3], blank, *ROWS[4:]], dict(OWN)
    del own[blank["key"]]
    mine = analyse(CASES, own)
    assert compare(CASES, rows, own) == [] == differ(mine, published(rows))
    assert (mine["verdict"], mine["missing"]) == ("not_computed", 1)
    rows[3] = blank | {"halving_gap": "0.1"}                             # No measurement may remain.
    assert len(compare(CASES, rows, own)) == 1
    late = OWN | {ROWS[0]["key"]: OWN[ROWS[0]["key"]] | {"reference_gap": .002}}
    assert any("had to stop" in line for line in compare(CASES, ROWS, late))


def test_program_reports_agreement_faults_and_absent_files(monkeypatch, tmp_path, capsys):
    class Inline:
        __init__ = __exit__ = lambda self, *_: None
        __enter__ = lambda self: self
        map = staticmethod(lambda _, chunks: [{case["key"]: OWN[case["key"]] for case in c} for c in chunks])
    good, rows = published(ROWS), [dict(row) for row in ROWS]
    rows[5]["feed"] = "1"
    for name, value in (("ProcessPoolExecutor", Inline), ("yield_cpu", lambda: None), ("load", lambda: CASES)):
        monkeypatch.setattr(recheck, name, value)
    wrong = good | {"verdict": "supported"}
    for given, analysis, lines in ((ROWS, good, 0), (rows, good, 1), (ROWS, wrong, 1)):
        monkeypatch.setattr(recheck, "public", lambda: (given, analysis))
        assert recheck.main() is bool(lines)
        assert json.loads(capsys.readouterr().out)["mismatches"] == lines

    docs = tmp_path / "docs/experiments"
    docs.mkdir(parents=True)
    (tmp_path / "reference").mkdir()
    program = shutil.copy(Path(recheck.__file__), tmp_path / "reference")
    for name in ("005-panel.json", "005.md"):
        shutil.copy(recheck.DOCS / name, docs)
    done = subprocess.run([sys.executable, "-I", program], capture_output=True, text=True)
    assert done.returncode == 1 and "Absent" in done.stderr and "005-analysis.json" in done.stderr
    (docs / "005-panel.json").write_bytes((docs / "005-panel.json").read_bytes().replace(b"59589", b"59588", 1))
    done = subprocess.run([sys.executable, "-I", program], capture_output=True, text=True)
    assert done.returncode == 1 and "not the registered one" in done.stderr
