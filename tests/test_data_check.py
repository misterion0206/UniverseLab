"""Damaged public evidence must be refused, and the refusal must name the case and column."""
from copy import deepcopy
from functools import lru_cache
import shutil
import sqlite3

import pytest

from tools import data_check as D


@lru_cache(maxsize=None)
def published(name):
    data, problems = D.load(name)
    assert problems == []
    return data


def damaged(name, file):
    """Only the damaged table is copied, because the panels are large."""
    data = dict(published(name))
    data[file] = deepcopy(data[file])
    return data


def refuse(name, data, *words):
    problems, summary = D.examine(name, data)
    assert summary is None and problems
    assert any(all(word in line for word in words) for line in problems), problems[:5]


def repeating(rows):
    """First case with a recorded cycle, so that the cycle columns are in use."""
    return next(r for r in rows if r.get("first_repeat"))


@pytest.mark.parametrize("name", list(D.CHECKS))
def test_published_evidence_passes_and_matches_its_freeze(name):
    data, summary = D.trusted(name)
    assert summary and data
    assert not D.frozen(name)  # None without the history, as in a source archive.


@pytest.mark.parametrize("name, file, column", [
    (f"EXP-{file[:3]}", file, column) for file, columns in D.COLUMNS.items() for column in columns
    if f"EXP-{file[:3]}" in D.CHECKS])  # A contract may be written before its results exist.
@pytest.mark.parametrize("value", ["", "x", "-1"])
def test_every_column_refuses_blank_text_and_negative(name, file, column, value):
    data = damaged(name, file)
    if file == "002-verify.csv":
        row = next(r for r in data[file] if r["wrong_boundary_cells"])
    else:
        used = [r for r in data[file] if r[column]]
        if not used and value == "":
            pytest.skip("no published case uses this column")
        row = next((r for r in used if r.get("first_repeat")), (used or data[file])[0])
    key = row.get("key") or row.get("case") or row["pair"]
    row[column] = value
    refuse(name, data, column if column not in ("case", "pair", "key", "level") or file >= "004"
           and column == "level" else "case", *([] if column in ("case", "pair", "key") else [key]))


def change(**values):
    return lambda rows: repeating(rows).update(values)


BAD = {
    "another valid digest as world": (change(world="0" * 64), "world", "not the identity"),
    "upper-case digest": (lambda r: r[0].update(stream_sha256=r[0]["stream_sha256"].upper()),
                          "stream_sha256", "not a SHA-256"),
    "short digest": (lambda r: r[0].update(stream_sha256="abc"), "stream_sha256", "not a SHA-256"),
    "negative start": (change(initial_on="-3"), "initial_on", "not a whole number"),
    "start of another seed": (lambda r: r[0].update(initial_on=str(int(r[0]["initial_on"]) + 1)),
                              "initial_on", "starts with"),
    "more open cells than cells": (change(final_on="999999"), "final_on", "outside"),
    "minus one open cells": (change(final_on="-1"), "final_on", "not a whole number"),
    "number Python would accept": (change(final_on="1_0"), "final_on", "not a whole number"),
    "infinite cost": (change(observe_cpu_s="inf"), "observe_cpu_s", "finite cost"),
    "no attempt for a finished case": (change(verify_attempts="0"), "verify_attempts", "outside"),
    "wrong period": (change(period="7777"), "period", "outside"),
    "half a cycle": (change(entry=""), "entry", "missing while"),
    "repeat after the end": (change(first_repeat="1025"), "first_repeat", "outside"),
    "shorter run": (change(actual_steps="1023"), "actual_steps", "incomplete window"),
    "missing case": (lambda r: r.pop(5), "case", "missing from the table"),
    "repeated case": (lambda r: r.append(dict(r[5])), "case", "listed 2 times"),
    "swapped cases": (lambda r: r.insert(0, r.pop(9)), "case", "order differs"),
    "unfinished case with a result": (change(status="missing"), "frames", "unfinished case carries"),
    "unknown status": (lambda r: r[0].update(status="ok"), "status", "unknown status"),
    "copied stream": (lambda r: r[0].update(stream_sha256=r[1]["stream_sha256"]),
                      "stream_sha256", "shared by 2"),
}


@pytest.mark.parametrize("name", ["EXP-003", "EXP-004"])
@pytest.mark.parametrize("what", list(BAD))
def test_known_kinds_of_damage(name, what):
    file = f"{name[4:]}-results.csv"
    data = damaged(name, file)
    edit, column, reason = BAD[what]
    edit(data[file])
    refuse(name, data, column, reason)


def test_exchanged_results_of_two_worlds_are_refused():
    data = damaged("EXP-004", "004-results.csv")
    first, second = data["004-results.csv"][0], data["004-results.csv"][3]
    for column in D.COLUMNS["004-results.csv"][4:]:
        first[column], second[column] = second[column], first[column]
    refuse("EXP-004", data, first["key"], "world")


def test_empty_world_cannot_oscillate():
    data = damaged("EXP-004", "004-results.csv")
    row = next(r for r in data["004-results.csv"] if r["period"] not in ("", "1"))
    row["final_on"] = "0"
    refuse("EXP-004", data, row["key"], "period must be 1")


@pytest.mark.parametrize("name", ["EXP-002", "EXP-003", "EXP-004"])
def test_unfinished_case_is_never_a_negative(name):
    """Even an honest gap is refused as long as the published summary counts every case."""
    file = f"{name[4:]}-{'observe' if name == 'EXP-002' else 'results'}.csv"
    data = damaged(name, file)
    row = next(r for r in data[file] if not r["first_repeat"])
    keep = {"case", "pair", "key", "level", "rule", "seed", "attempts", "cpu_s", "elapsed_s",
            "peak_bytes", *D.COSTS}
    row.update({k: "" for k in row if k not in keep}, status="stopped" if name == "EXP-002" else "missing")
    if name == "EXP-004":
        data["004-ledger.json"] = dict(data["004-ledger.json"], unfinished=[dict(key=row["key"])])
    refuse(name, data, "analysis", "missing" if name != "EXP-002" else "no_repeat")


def numbers(value, at=()):
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in numbers(v, (*at, k))]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in numbers(v, (*at, i))]
    return [] if value is None or isinstance(value, str) else [at]


@pytest.mark.parametrize("name", list(D.CHECKS))
def test_every_published_number_of_the_analysis_is_checked(name):
    file = f"{name[4:]}-analysis.json"
    data = damaged(name, file)
    mine, public = D.examine(name, data)[1], data[file]
    paths = numbers(public)
    assert len(paths) > 50
    for path in paths:
        *parents, last = path
        spot = public
        for part in parents:
            spot = spot[part]
        old = spot[last]
        spot[last] = not old if isinstance(old, bool) else old + 1
        assert D.differ(mine, public, "analysis"), path
        spot[last] = old
    assert D.differ(mine, public, "analysis") == []


@pytest.mark.parametrize("name, old, new", [
    ("EXP-002", "N=2、D=170", "N=3、D=170"), ("EXP-002", "| R06-S7 | 872", "| R06-S7 | 871"),
    ("EXP-003", "低密度檢出 80／256", "低密度檢出 81／256"), ("EXP-003", "103.08", "103.80"),
    ("EXP-004", "| 全滅 | 542", "| 全滅 | 524"), ("EXP-004", "0.0825 | 39", "0.0852 | 39"),
    ("EXP-004", "| 觀測 | 3456 | 288.56", "| 觀測 | 3456 | 285.66"),
    ("EXP-004", "+47 | +20 | +28", "+95 | 0 | 0"),
    ("EXP-005", "28／4／32", "28／3／33"), ("EXP-005", "| coarse | 57", "| coarse | 75"),
    ("EXP-005", "總判定：支持", "總判定：未定"),
    ("EXP-006", "69／17／426", "69／11／432"), ("EXP-006", "| 少一條邊 | 795", "| 少一條邊 | 759"),
    ("EXP-006", "| 1024 | 0.0713", "| 1024 | 0.0731"), ("EXP-006", "| 週期 2 | 307", "| 週期 2 | 370")])
def test_report_must_agree_with_the_table(name, old, new):
    file = f"{name[4:]}-results.md"
    data = dict(published(name))
    assert old in data[file]
    data[file] = data[file].replace(old, new)
    assert any("report" in line for line in D.examine(name, data)[0])


def test_ledger_summary_must_agree_with_the_table():
    data = damaged("EXP-004", "004-ledger.json")
    data["004-ledger.json"]["use"][0]["attempts"] -= 1
    refuse("EXP-004", data, "ledger", "attempts")
    data = damaged("EXP-004", "004-ledger.json")
    data["004-ledger.json"]["use"][2]["cpu_s"] = -5
    refuse("EXP-004", data, "ledger", "impossible")


@pytest.mark.parametrize("change, word", [
    (lambda c: c[0].update(seed=c[3]["seed"]), "seed is used twice"),
    (lambda c: c[0].update(rule=c[12]["rule"]), "rule number"),
    (lambda c: c[0].update(detailed=not c[0]["detailed"]), "detailed"),
    (lambda c: c.pop(), "registered rules")])
def test_altered_panel_is_refused(change, word):
    data = damaged("EXP-004", "004-panel.json")
    change(data["004-panel.json"]["cases"])
    refuse("EXP-004", data, "panel", word)


@pytest.mark.parametrize("edit, word", [
    (lambda t: "\ufeff" + t, "encoding"), (lambda t: t.replace("\n", "\r\n"), "encoding"),
    (lambda t: t[:-1], "encoding"), (lambda t: t.replace("final_on", "final", 1), "header"),
    (lambda t: t.replace(",done,", ",done", 1), "values for")])
def test_file_form_is_strict(edit, word):
    path = D.ROOT / D.DOCS / "003-results.csv"
    problems = []
    D.table(edit(path.read_bytes().decode()), path.name, problems)
    assert any(word in line for line in problems)


def copy(tmp_path):
    shutil.copytree(D.ROOT / D.DOCS, tmp_path / D.DOCS)
    return tmp_path


def test_any_changed_or_lost_file_fails_its_fingerprint(tmp_path):
    root = copy(tmp_path)
    table = root / D.DOCS / "004-results.csv"
    text = table.read_bytes()
    assert D.fingerprints("EXP-004", root) == []
    # A believable digest that no range or identity can expose.
    row = next(r for r in published("EXP-004")["004-results.csv"] if not r["first_repeat"])
    table.write_bytes(text.replace(row["stream_sha256"].encode(), b"a" * 64))
    with pytest.raises(ValueError, match="004-results.csv: fingerprint"):
        D.trusted("EXP-004", root)
    (root / D.DOCS / "004-ledger.json").unlink()
    with pytest.raises(ValueError, match="004-ledger.json"):
        D.trusted("EXP-004", root)


@pytest.mark.parametrize("name", ["EXP-003", "EXP-004"])
def test_replay_exposes_a_believable_digest(name):
    """The frozen programs differ from the replay, so agreement is evidence of its own."""
    file = f"{name[4:]}-results.csv"
    data = damaged(name, file)
    assert D.replayed(name, data, 1) == []
    data[file][0]["stream_sha256"] = "a" * 64
    assert D.examine(name, data)[0] == []  # Nothing else can know.
    assert len(D.replayed(name, data, 1)) == 1


def test_ledger_comparison_is_read_only_and_finds_a_difference(tmp_path):
    rows = published("EXP-003")["003-results.csv"][:1]
    stream = bytes(32 * 1025)
    record = dict(world=rows[0]["world"], initial_on=int(rows[0]["initial_on"]),
                  final_on=int(rows[0]["final_on"]), cycle=None)
    with sqlite3.connect(tmp_path / "ledger.db") as db:
        db.execute("CREATE TABLE observations(key,record,stream)")
        db.execute("INSERT INTO observations VALUES(?,?,?)", (
            f"{rows[0]['pair']}-{rows[0]['level']}", D.json.dumps(record), stream))
    db.close()
    before = (tmp_path / "ledger.db").read_bytes()
    found = D.against_ledger("EXP-003", {"003-results.csv": rows}, tmp_path)
    assert found == [f"{rows[0]['pair']}-{rows[0]['level']}: stream_sha256: differs from the ledger"]
    assert (tmp_path / "ledger.db").read_bytes() == before


def test_frozen_analysis_really_accepts_what_this_tool_refuses():
    """Why this tool exists. The frozen program is kept as it was."""
    from lab.exp004_analysis import analyze
    data = damaged("EXP-004", "004-results.csv")
    row = repeating(data["004-results.csv"])
    row.update(world="0" * 64, stream_sha256="x", initial_on="-5", final_on="-1")
    assert analyze(data["004-panel.json"]["cases"], data["004-results.csv"])["missing"] == 0
    refuse("EXP-004", data, row["key"], "final_on")


def field(what):
    """Damage one finished field case. Returns the data and the case."""
    data = damaged("EXP-005", "005-results.csv")
    row = next(r for r in data["005-results.csv"] if r["open_boundary"])
    row.update(what(row))
    return data, row["key"]


@pytest.mark.parametrize("what, column, reason", [
    (lambda r: dict(step_world=r["half_world"]), "step_world", "not the identity"),
    (lambda r: dict(step_world=r["half_world"], half_world=r["step_world"]), "half_world", "not the identity"),
    (lambda r: dict(step_spread_0="0.2"), "step_spread_0", "not the spread of this start"),
    (lambda r: dict(half_spread_1024="1.5"), "half_spread_1024", "larger than any concentration"),
    (lambda r: dict(half_spread_1024=str(float(r["half_spread_1024"]) + .05)), "half_spread_1024", "halving_gap"),
    (lambda r: dict(reference_spread=str(float(r["reference_spread"]) + .05)), "reference_spread", "reference_gap"),
    (lambda r: dict(split_tick="7"), "split_tick", "disagrees"),
    (lambda r: dict(halving_gap="0.5"), "split_tick", "disagrees"),
    (lambda r: dict(reference_gap="0.5"), "reference_gap", "stopped the batch"),
    (lambda r: dict(step_spread_64="nan"), "step_spread_64", "finite"),
    (lambda r: dict(open_boundary=""), "open_boundary", "finite"),
    (lambda r: dict(status="missing"), "stream_sha256", "unfinished case carries")])
def test_impossible_field_measurements_are_refused(what, column, reason):
    data, key = field(what)
    refuse("EXP-005", data, key, column, reason)


def test_a_believable_change_of_structure_contradicts_the_analysis():
    def flip(row):  # Every bound still holds. Only the published totals can tell.
        low = {c: "0.0001" for c in ("step_spread_1024", "half_spread_1024", "reference_spread")}
        return low if float(row["step_spread_1024"]) > .01 else {c: "0.05" for c in low}
    data, _ = field(flip)
    refuse("EXP-005", data, "analysis", "structured")


def test_a_field_gap_is_not_a_negative():
    data, key = field(lambda r: {k: "" for k in r if k in (*D.again5.MEASURED, "step_world", "half_world",
                                                           "stream_sha256")} | dict(status="missing"))
    data["005-ledger.json"] = dict(data["005-ledger.json"])
    refuse("EXP-005", data, "analysis", "missing")


def network_case(pick, what):
    data = damaged("EXP-006", "006-results.csv")
    row = next(r for r in data["006-results.csv"] if pick(r))
    row.update(what(row))
    return data, row["key"]


@pytest.mark.parametrize("pick, what, column, reason", [
    (lambda r: r["level"] == "rewired", dict(largest_degree="9"), "largest_degree", "eight neighbours"),
    (lambda r: r["level"] == "lattice", dict(components="2"), "components", ""),
    (lambda r: r["level"] == "random", dict(largest_degree="256"), "largest_degree", ""),
    (lambda r: r["level"] == "lattice", dict(world="0" * 64), "world", "not the identity"),
    (lambda r: r["level"] == "random", dict(topology_seed="5"), "topology_seed", ""),
    (lambda r: r["one_edge_less"] == "", dict(one_edge_less="3"), "one_edge_less", "no controls"),
    (lambda r: r["one_edge_less"] == "same", dict(one_edge_less="0"), "one_edge_less", ""),
    (lambda r: r["repeated"] == "0", dict(repeated="1"), "repeated", "cycle columns"),
    (lambda r: r["level"] == "random", dict(frames="1024"), "frames", "incomplete verification")])
def test_impossible_networks_are_refused(pick, what, column, reason):
    data, key = network_case(pick, lambda r: what)
    refuse("EXP-006", data, key, column, reason)


def test_a_believable_repeat_contradicts_the_network_analysis():
    data, _ = network_case(lambda r: r["repeated"] == "0" and r["level"] == "rewired", lambda r: dict(
        repeated="1", first_repeat="900", entry="100", period="800"))
    refuse("EXP-006", data, "analysis", "detected")
