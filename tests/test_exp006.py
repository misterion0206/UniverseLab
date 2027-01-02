"""Calibration rules and synthetic tables only. No formal world is evaluated here."""
import ast
import csv
from dataclasses import replace
import io
import json

import pytest

from lab import batch, exp006, exp006_analysis as analysis
from lab.graph import edges
from reference import graph_reference as ref

PANEL = exp006.cases()
ROWS = exp006.calibration()[:12]
CALIBRATION = json.loads((exp006.DOCS / "006-calibration.json").read_text(encoding="ascii"))


def test_panel_is_fresh_balanced_and_rebuilt():
    rules, population = {r["rule"] for r in PANEL}, [exp006.rule(*p) for p in exp006.population()]
    old = {r["rule"] for name in ("probe_256", "probe_1024", "cases") for r in CALIBRATION[name]}
    assert len(population) == len(set(population)) == 1656 and rules < set(population)
    assert len(rules) == 512 and len(old) == 210 and not rules & old
    assert len(PANEL) == 6144 and sum(r["detailed"] for r in PANEL) == 1536
    assert [(r["key"], r["seed"], r["topology_seed"]) for r in CALIBRATION["cases"]] == [
        (r["key"], r["seed"], r["topology_seed"]) for r in exp006.calibration()]
    seeds = [s for r in PANEL for s in (r["seed"], r["topology_seed"]) if s]
    assert len(set(seeds)) == len(seeds) == 6144 + 4096
    assert len({exp006.world(r).world_id for r in PANEL}) == 6144


def test_arrangements_differ_only_in_the_way_described():
    """Same nodes and edges. Rewiring keeps every degree, the random network does not."""
    for row in ROWS[:3]:
        network = exp006.around(row)
        engine = edges(row["level"], exp006.TOPOLOGIES[row["level"]], row["topology_seed"])
        assert {frozenset(e) for e in engine} == {
            frozenset((a, b)) for a, near in enumerate(network) for b in near}
        degrees = list(map(len, network))
        assert len(network) == 256 and sum(degrees) == 2048
        assert (set(degrees) == {8}) == (row["level"] != "random")
    lattice = exp006.around(ROWS[0])
    opened = exp006.wrong_network(ROWS[0], lattice)
    assert sorted(set(map(len, opened))) == [3, 5, 8]
    assert exp006.components(lattice) == 1
    assert exp006.components([{1}, {0}, set(), {4}, {3}]) == 3


def lines(repeats, missing=(), **change):
    """repeats(row) says whether a repeat is detected."""
    out = []
    for r in PANEL:
        line = dict.fromkeys(analysis.COLUMNS, "")
        line.update({k: analysis.text(r[k]) for k in analysis.PANEL_COLUMNS},
                    world=exp006.world(r).world_id, actual_steps="1024", frames="1025",
                    status="missing" if r["key"] in missing else "done", final_on="0",
                    components="1", largest_degree="17" if r["level"] == "random" else "8",
                    repeated="0", initial_on="70", stream_sha256="a" * 64, peak_bytes="9",
                    **dict.fromkeys(("observe_attempts", "verify_attempts"), "1"),
                    **dict.fromkeys(("observe_cpu_s", "verify_cpu_s", "elapsed_s"), "0.5"))
        if repeats(r):
            line.update(repeated="1", first_repeat="9", entry="8", period="1")
        if r["detailed"]:
            line.update(dict.fromkeys(analysis.CONTROLS, "3"), one_edge_less="same")
        if line["status"] == "missing":
            line.update(dict.fromkeys(analysis.EVIDENCE, ""))
        out.append({**line, **change})
    return out


def upto(levels, count, seeds=4):
    chosen = set(list(dict.fromkeys(r["rule"] for r in PANEL))[:count])
    return lambda r: r["level"] in levels and r["rule"] in chosen and int(r["key"].split("-S")[1][0]) <= seeds


def test_every_verdict_can_be_reached():
    def verdicts(repeats, **more):
        found = analysis.analyze(PANEL, lines(repeats, **more))
        return found["primary"]["verdict"], found["secondary"]["verdict"]

    assert verdicts(upto(["rewired"], 8)) == ("supported", "supported")
    assert verdicts(upto(["rewired"], 7)) == ("undecided", "undecided")  # 7 to 0 is p = 0.016.
    assert verdicts(upto(["rewired", "lattice"], 8)) == ("supported", "undecided")
    assert verdicts(upto(["random", "lattice"], 8)) == ("contradicted", "contradicted")
    assert verdicts(upto(["rewired"], 9), missing={"R001-S1-random"}) == ("not_computed", "supported")


def test_descriptions_keep_gains_and_losses_apart():
    result = analysis.analyze(PANEL, lines(upto(["rewired"], 8, seeds=3)))
    assert result["primary"]["mean"] == 6 / 512 and result["primary"]["positive"] == 8
    change = result["descriptive"]["end_state_change"]["degrees"]
    assert change["more"] == dict(fixed_empty=24, not_detected=-24, rules=8)
    assert change["fewer"] == {} and change["equal"] == dict(not_detected=0, rules=504)
    assert result["descriptive"]["disconnected"] == dict(lattice=0, rewired=0, random=0)
    assert result["controls"] == dict(cases=1536, told_apart=dict(
        one_edge_less=0, other_network=1536, birth_at_2=1536, other_start=1536))


def test_damaged_tables_are_refused():
    good = lines(upto(["rewired"], 8))
    changes = [dict(seed="1"), dict(topology_seed="5"), dict(level="ring"), dict(key="R999"),
               dict(actual_steps="1023"), dict(frames="1024"), dict(world=good[1]["world"]),
               dict(components="0"), dict(largest_degree="9"), dict(repeated="1"),
               dict(repeated=""), dict(period="1"), dict(final_on="-1"), dict(final_on="257"),
               dict(initial_on="257"), dict(stream_sha256="x"), dict(status="banana"),
               dict(status="missing"), dict(observe_attempts="0"), dict(verify_cpu_s="-1"),
               dict(elapsed_s="nan"), dict(peak_bytes="0"), dict(components="2", level="lattice"),
               dict(repeated="1", first_repeat="9", entry="7", period="2"),
               dict(other_start="" if PANEL[0]["detailed"] else "3")]
    for change in changes:
        with pytest.raises(ValueError):
            analysis.read(PANEL, [{**good[0], **change}])
    with pytest.raises(ValueError):
        analysis.read(PANEL, [good[0], good[0]])
    assert analysis.analyze(PANEL, good[1:])["missing"] == 1


def test_design_lists_every_project_file_it_runs():
    """Follow the imports, so a later edit to a helper cannot slip past the freeze."""
    root, seen, todo = exp006.DOCS.parents[1], set(), ["lab/exp006.py", "lab/exp006_analysis.py"]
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
    assert seen <= set(exp006.EXPERIMENT.required)


@pytest.fixture
def short(monkeypatch):
    for module in (exp006, analysis):
        monkeypatch.setattr(module, "END", 80)


def test_calibration_batch_to_table(tmp_path, monkeypatch, short):
    monkeypatch.setattr(batch, "preflight", lambda e: (e.cases(), "test"))
    monkeypatch.setattr(batch, "design_digest", lambda e: "test")
    for name, value in (("lower_priority", None), ("pressure", None), ("peak_memory", 1)):
        monkeypatch.setattr(batch, name, lambda *a, v=value: v)
    monkeypatch.setattr(batch, "SETTLE", 0)
    experiment = replace(exp006.EXPERIMENT, cases=lambda: ROWS)
    batch.run(experiment, tmp_path, "observe")
    batch.run(experiment, tmp_path, "verify")
    output = io.StringIO()
    with batch.connect(tmp_path) as db:
        analysis.export(db, experiment, output)
    results = analysis.read(ROWS, csv.DictReader(io.StringIO(output.getvalue())))
    saved = {r["key"]: r for r in CALIBRATION["cases"]}
    for row in ROWS:
        cycle = saved[row["key"]]["cycle"]
        assert results[row["key"]]["first"] == (cycle[0] if cycle and cycle[0] <= 80 else None)
        assert bool(results[row["key"]]["controls"]) == row["detailed"]


def test_wrong_evidence_is_refused(short):
    for row in (r for r in ROWS[:12] if r["detailed"]):
        record, stream = exp006.observe(row, lambda: None)
        exp006.check(row, record, stream)
        exp006.verify(row, record, stream, lambda: None)
        others = [dict(row, seed=row["seed"] + 1), dict(row, rule="G:B3/S2,3")]
        if row["topology_seed"]:
            others.append(dict(row, topology_seed=row["topology_seed"] + 1))
        for other in others:
            with pytest.raises(ValueError):
                exp006.check(other, record, stream)
            with pytest.raises(ValueError):
                exp006.verify(other, record, stream, lambda: None)
        damaged = stream[:-1] + bytes([stream[-1] ^ 1])
        with pytest.raises(ValueError):
            exp006.verify(row, record, damaged, lambda: None)


def test_reference_switches_off_a_node_beyond_every_listed_count():
    hub = [set(range(1, 11))] + [{0} for _ in range(10)]
    assert ref.advance([[1] * 11], hub, [1], list(range(9)), 0)[0] == [0] + [1] * 10
