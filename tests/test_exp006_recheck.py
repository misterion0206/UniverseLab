"""Calibration rules and synthetic tables only. No formal world is evaluated here."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from lab import exp006, exp006_analysis
from reference import exp006_recheck as recheck
from reference.exp006_recheck import (CONTROLS, END, IDENTITY, MEASURED, NODES, analyse, compare, differ,
                                      networks, pack, parse, parts, simulate, starts, step, tables, work)

CASES = json.loads((recheck.DOCS / "006-calibration.json").read_text(encoding="ascii"))["cases"]
CASES = [case | {"detailed": "controls" in case} for case in CASES]
# Two rules: one that repeats often and one whose networks without a wrapped edge visit the same states.
SAME = next(case["rule"] for case in CASES if case.get("controls", {}).get("one_edge_less", 0) is None)
MINE = [case for case in CASES if case["rule"] in (CASES[0]["rule"], SAME)]
SEEDS = [case["topology_seed"] for case in MINE]


def measured(case):
    """Columns of one calibration case. The calibration file holds no digest and no first count."""
    repeat, period = case["cycle"] or ("", "")
    marks = {name: "same" if tick is None else tick for name, tick in (case.get("controls") or {}).items()}
    return dict.fromkeys(CONTROLS, "") | marks | dict(
        actual_steps=END, frames=END + 1, initial_on=70, final_on=case["final_on"], stream_sha256="a" * 64,
        repeated=int(repeat != ""), first_repeat=repeat, period=period,
        entry=repeat - period if repeat else "", components=case.get("components", 1),
        largest_degree=case.get("largest_degree", 8))


def table(cases, own):
    """The public form of these results, with the columns that the program does not compare."""
    rows = []
    for case in cases:
        line = dict.fromkeys(exp006_analysis.COLUMNS, "1") | dict(status="done")
        line["world"] = exp006.world(case).world_id
        line |= {name: recheck.text(case[name]) for name in ("key", *IDENTITY)}
        rows.append(line | {name: str(value) for name, value in own[case["key"]].items()})
    return rows


OWN = {case["key"]: measured(case) for case in CASES}


@pytest.fixture(scope="module")
def public():
    """Calibration results. Digests, first counts and network columns come from the registered code."""
    full = {}
    for case in MINE:
        record, _ = exp006.observe(case, lambda: None)
        network = exp006.around(case)
        full[case["key"]] = OWN[case["key"]] | dict(
            initial_on=record["initial_on"], stream_sha256=record["stream_sha256"],
            components=exp006.components(network), largest_degree=max(map(len, network)))
    return table(MINE, full)


@pytest.fixture(scope="module")
def own():
    return work(MINE)


def published(rows, cases=CASES):
    return json.loads(json.dumps(exp006_analysis.analyze(cases, rows)))


def test_start_network_and_step_match_plain_loops():
    cases, seed = MINE[:3], MINE[0]["seed"]
    s, plain = seed, []
    for _ in range(NODES):
        s = (s ^ (s << 13)) & 0xFFFFFFFF
        s ^= s >> 17
        s = (s ^ (s << 5)) & 0xFFFFFFFF
        plain.append(s < recheck.CUTOFF)
    assert starts([seed])[0].tolist() == plain
    linked = networks(cases, [case["topology_seed"] for case in cases])
    for case, mine in zip(cases, linked):
        assert [set(np.flatnonzero(row)) for row in mine] == exp006.around(case)
    cells = (np.random.default_rng(6).random((3, NODES)) < .5).astype(np.uint8)
    cells[2] = 1                                                         # Reaches counts above 8.
    laws = [parse("G:B1,4/S"), parse("G:B3/S0,8"), parse("G:B8/S2,3,4,5,6,7,8")]
    got = step(cells, pack(linked), tables(laws))
    for w, (born, keep) in enumerate(laws):
        for node in range(NODES):
            near = sum(int(cells[w, n]) for n in range(NODES) if linked[w, node, n])
            assert got[w, node] == (near in (keep if cells[w, node] else born))
    pieces = np.zeros((NODES, NODES), dtype=bool)
    for a, b in ((0, 1), (1, 255), (7, 9)):
        pieces[a, b] = pieces[b, a] = True
    assert parts(pieces) == NODES - 3 and parts(linked[0]) == 1


def test_full_run_agrees_with_calibration_and_every_changed_cell_is_found(own, public):
    assert compare(MINE, public, own) == []
    assert any(row["one_edge_less"] == "same" for row in public) and any(row["period"] for row in public)
    at = next(i for i, case in enumerate(MINE) if case["detailed"])
    for column in ("status", *IDENTITY, *MEASURED):
        changed = [dict(row) for row in public]
        changed[at][column] += "1"
        assert [line.split()[1] for line in compare(MINE, changed, own)] == [column]
    assert compare(MINE, public[1:], own) and compare(MINE, public + public[:1], own)
    assert compare(MINE, public + [public[0] | {"key": "R999-S1-random"}], own)


def test_changed_rule_network_or_start_is_found(public, monkeypatch):
    def found(cases=MINE, linked=None):
        lines = compare(MINE, public, simulate(cases, linked=linked))
        return {line.split(":")[0] for line in lines if ": stream_sha256 " in line}
    drawn = {case["key"] for case in MINE if case["topology_seed"]}
    linked = networks(MINE, SEEDS)
    assert found(linked=linked) == set()
    born, keep = zip(*(parse(case["rule"]) for case in MINE))
    wrong = [case | {"rule": "G:B{}/S{}".format(*(",".join(map(str, sorted(x))) for x in (b ^ {2}, k)))}
             for case, b, k in zip(MINE, born, keep)]
    assert found(wrong, linked) == {case["key"] for case in MINE}
    assert found([case | {"seed": case["seed"] + 1} for case in MINE], linked) == {case["key"] for case in MINE}
    monkeypatch.setattr(recheck, "TRIALS", 9)
    assert found() == {case["key"] for case in MINE if case["level"] == "rewired"}
    assert found([case | {"topology_seed": case["topology_seed"] and case["topology_seed"] + 1}
                  for case in MINE]) == drawn


def test_analysis_matches_the_registered_program_and_a_changed_one_is_found():
    mine, rows = analyse(CASES, OWN), table(CASES, OWN)
    public = published(rows)
    assert differ(mine, public) == []
    # The numbers that the design page prints for the calibration.
    got = [mine["primary"], mine["secondary"], mine["descriptive"]["lattice_random"]]
    assert [(x["positive"], x["negative"], round(x["mean"], 3)) for x in got] == [
        (27, 5, .106), (15, 6, .056), (24, 13, .05)]
    assert mine["controls"]["cases"] == 120
    assert [mine["controls"]["told_apart"][name] for name in CONTROLS[:2]] == [120 - 57, 120 - 1]
    public["primary"]["verdict"] = "undecided"
    public["secondary"]["sign_p"] += 1e-6
    public["descriptive"]["end_state_change"]["grid"]["more"]["rules"] -= 1
    public["descriptive"]["disconnected"]["random"] += 1
    del public["descriptive"]["windows"]["256"]
    public["descriptive"]["end_state"]["lattice"]["period_9"] = 1
    assert len(differ(mine, public)) == 6

    # A missing world only stops the comparisons that need it.
    lost = next(case["key"] for case in CASES if case["level"] == "random" and not case["detailed"])
    rest = {key: row for key, row in OWN.items() if key != lost}
    rows = [row | dict.fromkeys(exp006_analysis.EVIDENCE, "") | {"status": "missing"} if row["key"] == lost
            else row for row in rows]
    mine = analyse(CASES, rest)
    assert compare(CASES, rows, rest) == [] == differ(mine, published(rows))
    assert (mine["primary"]["verdict"], mine["missing"]) == ("not_computed", 1)
    assert mine["secondary"]["verdict"] == "undecided"
    assert len(compare(CASES, [row | {"frames": "1025"} for row in rows], rest)) == 1


def test_every_verdict_can_be_reached():
    def verdicts(better, upto):
        own = {case["key"]: OWN[case["key"]] | (
            dict(repeated=1, first_repeat=9, entry=8, period=1)
            if case["level"] in better and int(case["key"][1:4]) <= upto
            else dict(repeated=0, first_repeat="", entry="", period="")) for case in CASES}
        mine = analyse(CASES, own)
        assert differ(mine, published(table(CASES, own))) == []
        return mine["primary"]["verdict"], mine["secondary"]["verdict"]
    assert verdicts({"rewired"}, 8) == ("supported", "supported")
    assert verdicts({"rewired"}, 7) == ("undecided", "undecided")        # Seven to zero is p = 0.016.
    assert verdicts({"random"}, 20) == ("contradicted", "undecided")
    assert verdicts({"lattice", "rewired"}, 20) == ("supported", "undecided")


def test_program_reports_agreement_faults_and_absent_files(own, public, monkeypatch, tmp_path, capsys):
    class Inline:
        __init__ = __exit__ = lambda self, *_: None
        __enter__ = lambda self: self
        map = staticmethod(lambda _, chunks: [{case["key"]: own[case["key"]] for case in c} for c in chunks])
    good, rows = published(public, MINE), [dict(row) for row in public]
    rows[5]["first_repeat"] += "1"
    for name, value in (("ProcessPoolExecutor", Inline), ("yield_cpu", lambda: None), ("load", lambda: MINE)):
        monkeypatch.setattr(recheck, name, value)
    wrong = good | {"primary": good["primary"] | {"verdict": "supported"}}
    for given, analysis, lines in ((public, good, 0), (rows, good, 1), (public, wrong, 1)):
        monkeypatch.setattr(recheck, "public", lambda: (given, analysis))
        assert recheck.main() is bool(lines)
        assert json.loads(capsys.readouterr().out)["mismatches"] == lines

    docs = tmp_path / "docs/experiments"
    docs.mkdir(parents=True)
    (tmp_path / "reference").mkdir()
    program = shutil.copy(Path(recheck.__file__), tmp_path / "reference")
    for name in ("006-panel.json", "006.md"):
        shutil.copy(recheck.DOCS / name, docs)
    done = subprocess.run([sys.executable, "-I", program], capture_output=True, text=True)
    assert done.returncode == 1 and "Absent" in done.stderr and "006-results.csv" in done.stderr
    payload = (docs / "006-panel.json").read_bytes()
    (docs / "006-panel.json").write_bytes(payload.replace(b"781602809", b"781602808", 1))
    done = subprocess.run([sys.executable, "-I", program], capture_output=True, text=True)
    assert done.returncode == 1 and "not the registered one" in done.stderr
