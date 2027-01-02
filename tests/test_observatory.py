"""The observatory only reads. Every test here tries to make it do something else."""
import base64
from contextlib import closing
import csv
import hashlib
import json
import sqlite3
import sys
from types import ModuleType

from fastapi.testclient import TestClient
import numpy as np
import pytest

from lab import api, checkpoints as cp, exp004, observatory, plans, research_view, trace, worlds, writer
from lab.density import DensityWorld
from lab.field import FieldWorld
from lab.graph import GraphWorld
from lab.volume import VolumeWorld
from lab.world_spec import WorldSpec

SPECS = {
    "grid": WorldSpec("B3/S23", 5),
    "volume": VolumeWorld("3D:B5/S4,5", 7, shape_zyx=(6, 8, 10)),
    "field": FieldWorld(160_000, 80_000, 30_000, 55_000, 3, 4, shape_yx=(16, 16), grain=4),
    "graph": GraphWorld("G:B3/S2,3", 11, sizes=(8, 8), memory=1),
}
END = 70
H = "/api/history/"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path)
    monkeypatch.setattr(cp.retention, "RESERVE", 0)
    monkeypatch.delenv("UNIVERSELAB_LEDGERS", raising=False)
    return TestClient(api.app)


def archive(folder, ticks=END):
    """One run of every family, committed by the real writer."""
    with closing(sqlite3.connect(folder / "runs.db")) as db:
        cp.initialize(db)
        for name, spec in SPECS.items():
            run = plans.start(db, name, spec, plans.ObservationPlan(END))
            with writer.hold(db) as lease:
                while run.tick < ticks:
                    run = cp.commit_chunk(db, run, lease=lease)


def expected(spec, end):
    law = worlds.law(spec)
    return [law.encode(state) for state in worlds.replay(law, end)]


def frames(client, **params):
    response = client.get(H + "frames", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def unpack(body, shape, count):
    raw = base64.b64decode(body["frames"])
    bits = np.unpackbits(np.frombuffer(raw, np.uint8))[:count * int(np.prod(shape))]
    return bits.reshape(count, *shape)


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(),
                                               p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("name", SPECS)
def test_every_family_replays_exact_states(client, tmp_path, name):
    archive(tmp_path)
    spec = SPECS[name]
    info = client.get(H + "world", params=dict(source="runs", key=name)).json()
    assert info["kind"] == name and info["tick"] == END and info["state"] == "complete"
    states = expected(spec, END)
    for start, stop in ((0, 32), (33, 47), (64, END + 1), (16, 17)):
        body = frames(client, source="runs", key=name, start=start, stop=stop)
        assert body["sha256"] == [hashlib.sha256(s).hexdigest() for s in states[start:stop]]
    law = worlds.law(spec)
    body = frames(client, source="runs", key=name, start=50, stop=53)
    if name == "field":
        shown = np.frombuffer(base64.b64decode(body["frames"]), np.uint8).reshape(3, 16, 16)
        v = np.stack([law.decode(s)[1] for s in states[50:53]])
        assert np.array_equal(shown, np.rint(np.clip(v / 0.5, 0, 1) * 255))
        assert info["grade"] == "tolerance" and info["hidden"]
    else:
        visible = [law.decode(s)[0] if name == "graph" else law.decode(s) for s in states[50:53]]
        assert np.array_equal(unpack(body, info["shape"], 3), np.stack(visible))


def test_hidden_layer_is_served_apart(client, tmp_path):
    archive(tmp_path)
    law = worlds.law(SPECS["graph"])
    state = law.decode(expected(SPECS["graph"], 20)[20])
    body = frames(client, source="runs", key="graph", start=20, stop=21, layer="hidden")
    assert np.array_equal(unpack(body, [64], 1)[0], state[1])
    response = client.get(H + "frames", params=dict(source="runs", key="grid", start=0, stop=1,
                                                    layer="hidden"))
    assert response.status_code == 422


def test_viewing_changes_no_file(client, tmp_path):
    archive(tmp_path)
    ledger(tmp_path, observed=2)
    before = snapshot(tmp_path)
    for name in SPECS:
        client.get(H + "world", params=dict(source="runs", key=name))
        frames(client, source="runs", key=name, start=40, stop=71)
    for url in ("runs", "experiments", "experiments/EXP-004", "ledger?name=EXP-004", "research",
                "resources", "world?source=EXP-004&key=R001-S1-small",
                "frames?source=EXP-004&key=R001-S1-small&start=0&stop=32",
                "check?source=EXP-004&key=R001-S1-small"):
        assert client.get(H + url).status_code == 200, url
    assert snapshot(tmp_path) == before


def test_history_routes_are_get_only():
    seen = [(route.path, route.methods) for route in api.app.routes if hasattr(route, "methods")]
    assert seen and all(methods <= {"GET", "HEAD"} for _, methods in seen)
    schema = api.app.openapi()["paths"]
    assert all(set(verbs) == {"get"} for verbs in schema.values())
    assert H + "check" in schema


def ledger(folder, observed):
    """A small real ledger in the batch layout, holding the first cases of EXP-004."""
    (folder / "exp004").mkdir()
    rows = exp004.cases()[:observed]
    with closing(sqlite3.connect(folder / "exp004" / "ledger.db")) as db, db:
        db.executescript("""
        CREATE TABLE attempts(id INTEGER PRIMARY KEY, phase TEXT, key TEXT, status TEXT,
            detail TEXT, cpu REAL, elapsed REAL, peak INTEGER, design TEXT);
        CREATE TABLE observations(key TEXT PRIMARY KEY, record TEXT, stream BLOB);""")
        for row in rows:
            record, stream = trace.measure(worlds.law(exp004.world(row)), lambda: None, exp004.END)
            db.execute("INSERT INTO observations VALUES(?,?,?)",
                       (row["key"], json.dumps(record), stream))
            db.execute("INSERT INTO attempts(phase,key,status,cpu) VALUES('observe',?,'done',1)",
                       (row["key"],))
    return rows


@pytest.mark.parametrize("source,key", [("EXP-002", "R06-S7"), ("EXP-003", "R01-S1-low"),
                                        ("EXP-004", "R001-S1-small")])
def test_recomputation_agrees_with_public_table(client, source, key):
    rows = client.get(H + "check", params=dict(source=source, key=key)).json()["rows"]
    compared = {r["name"]: r["same"] for r in rows if r["table"] is not None}
    assert {"first_repeat", "stream_sha256"} <= set(compared)
    assert all(compared.values())


def test_original_ledger_record_stands_beside_recomputation(client, tmp_path):
    row = ledger(tmp_path, observed=1)[0]
    rows = client.get(H + "check", params=dict(source="EXP-004", key=row["key"])).json()["rows"]
    digest = next(r for r in rows if r["name"] == "stream_sha256")
    assert digest["table"] == digest["ledger"] == digest["now"] and digest["same"]


def public(tmp_path, monkeypatch, number, lines, panel=True):
    """A documents folder with one experiment, so that discovery starts from files only."""
    docs = tmp_path / "public"
    docs.mkdir()
    if panel:
        (docs / f"{number}-panel.json").write_bytes(
            (observatory.DOCS / f"{number}-panel.json").read_bytes()
            if (observatory.DOCS / f"{number}-panel.json").is_file() else b"{}")
    with (docs / f"{number}-results.csv").open("w", encoding="utf-8", newline="") as file:
        table = csv.DictWriter(file, list(lines[0]))
        table.writeheader()
        table.writerows(lines)
    monkeypatch.setattr(observatory, "DOCS", docs)


def test_missing_case_is_not_negative_and_unseen_case_is_never_run(client, tmp_path, monkeypatch):
    first, second = exp004.cases()[:2]
    public(tmp_path, monkeypatch, "004",
           [dict(key=first["key"], status="missing", first_repeat="")])
    cases = client.get(H + "experiments/EXP-004").json()
    assert [c["status"] for c in cases[:2]] == ["missing", "unobserved"]
    built = []
    monkeypatch.setattr(observatory.worlds, "law", lambda spec: built.append(spec))
    for url in ("world", "check", "frames"):
        params = dict(source="EXP-004", key=second["key"], start=0, stop=1)
        assert client.get(H + url, params=params).status_code == 409
    assert not built, "A formal world that was never observed must not be computed"
    assert client.get(H + "world", params=dict(source="EXP-004", key="R999-S1-small")
                      ).status_code == 404


def test_recorded_but_unpublished_case_and_live_progress(client, tmp_path, monkeypatch):
    rows = ledger(tmp_path, observed=2)
    public(tmp_path, monkeypatch, "004", [dict(key="none", status="done")])
    info = client.get(H + "world", params=dict(source="EXP-004", key=rows[0]["key"])).json()
    assert info["state"] == "recorded" and info["published"] is None and info["ledger"]
    found = client.get(H + "experiments").json()[0]["ledger"]
    assert found["observed"] == 2 and found["latest"] == rows[1]["key"]
    with closing(sqlite3.connect(tmp_path / "exp004" / "ledger.db", isolation_level=None)) as lock:
        lock.execute("BEGIN EXCLUSIVE")  # A writer is committing.
        assert client.get(H + "ledger", params=dict(name="EXP-004")).json() == {"readable": False}


def test_experiments_are_found_from_files(client, tmp_path, monkeypatch):
    public(tmp_path, monkeypatch, "009", [dict(key="a", status="done", first_repeat="4",
                                               observe_cpu_s="0.5")], panel=False)
    found = client.get(H + "experiments").json()
    assert [e["id"] for e in found] == ["EXP-009"]
    assert not found[0]["replayable"] and "exp009" in found[0]["reason"]
    assert client.get(H + "experiments/EXP-009").status_code == 409
    entry = client.get(H + "research").json()["experiments"][0]
    assert entry["counts"]["levels"] == [dict(level="全部", detected=1, done=1)]
    assert all(not q["answers"] for q in entry["questions"]), "Nothing recorded means nothing shown"


def test_two_step_sizes_of_a_tolerance_case(client, tmp_path, monkeypatch):
    """The shape a field experiment has: world(row, substeps) and spread columns."""
    module = ModuleType("lab.exp009")
    module.END, module.SUBSTEPS = 16, (4, 8)
    module.cases = lambda: [dict(key="P1", seed=3)]
    module.world = lambda row, n: FieldWorld(160_000, 80_000, 30_000, 55_000, row["seed"], n,
                                             shape_yx=(16, 16), grain=4)
    monkeypatch.setitem(sys.modules, "lab.exp009", module)
    law = worlds.law(module.world(module.cases()[0], 8))
    spread = float(law.decode(expected(law.spec, 16)[16])[1].std())
    public(tmp_path, monkeypatch, "009",
           [dict(key="P1", status="done", half_spread_16=repr(spread))])
    info = client.get(H + "world", params=dict(source="EXP-009", key="P1", variant=1)).json()
    assert len(info["variants"]) == 2 and info["grade"] == "tolerance"
    rows = client.get(H + "check", params=dict(source="EXP-009", key="P1", variant=1)).json()["rows"]
    assert [r["name"] for r in rows] == ["half_spread_16"]
    assert rows[0]["difference"] == 0 and rows[0]["same"] is None
    assert client.get(H + "world", params=dict(source="EXP-009", key="P1", variant=2)
                      ).status_code == 422


def test_damaged_archive(client, tmp_path):
    archive(tmp_path)
    states = expected(SPECS["volume"], 70)
    for path in (tmp_path / "checkpoints").glob("*.bin"):
        path.write_bytes(b"broken")
    body = frames(client, source="runs", key="volume", start=68, stop=71)
    assert body["sha256"] == [hashlib.sha256(s).hexdigest() for s in states[68:]]
    (tmp_path / "runs.db").write_bytes(b"not a database" * 100)
    for url in ("runs", "world?source=runs&key=grid", "frames?source=runs&key=grid&start=0&stop=1"):
        response = client.get(H + url)
        assert response.status_code == 503 and "cannot be read" in response.json()["detail"], url


def test_absent_and_unknown(client, tmp_path):
    assert client.get(H + "runs").json() == []
    assert client.get(H + "world?source=runs&key=grid").status_code == 404
    assert not list(tmp_path.iterdir()), "Looking must not create an archive"
    archive(tmp_path)
    assert client.get(H + "world?source=runs&key=nope").status_code == 404
    with closing(sqlite3.connect(tmp_path / "runs.db")) as db, db:
        future = SPECS["grid"].to_bytes().replace(b'"engine":"1"', b'"engine":"future"')
        db.execute("INSERT INTO observations VALUES('later','x',?,?)", (future, '{"end":0}'))
        plans._record(db, "later", 1, 0)
    info = client.get(H + "world?source=runs&key=later").json()
    assert info["state"] == "unreadable" and not info["replayable"] and "future" in info["error"]
    for params, code in ((dict(start=0, stop=33), 422), (dict(start=70, stop=72), 422)):
        assert client.get(H + "frames", params=dict(source="runs", key="grid", **params)
                          ).status_code == code


def test_unfinished_run_says_who_holds_it(client, tmp_path):
    with closing(sqlite3.connect(tmp_path / "runs.db")) as db:
        cp.initialize(db)
        run = plans.start(db, "a", SPECS["grid"], plans.ObservationPlan(END))
        state = lambda: client.get(H + "world?source=runs&key=a").json()["state"]
        assert state() == "waiting"
        with writer.hold(db) as lease:
            cp.commit_chunk(db, run, lease=lease)
            assert state() == "leased"


def test_one_request_recomputes_a_bounded_stretch(client, monkeypatch):
    monkeypatch.setattr(observatory, "REACH", 100)
    response = client.get(H + "frames?source=EXP-003&key=R02-S1-low&start=500&stop=501")
    assert response.status_code == 409


@pytest.mark.parametrize("name", [
    "../../AGENTS.md", "..\\..\\AGENTS.md", "candidates/../004.md", "/etc/passwd",
    "C:/Windows/win.ini", "docs/tasks.toml", "AGENTS.md", "origin-tasks.toml", ""])
def test_only_public_files_are_served(client, name):
    assert client.get(H + "file", params=dict(name=name)).status_code == 404


def test_traversal_through_other_parameters(client):
    for url in ("experiments/EXP-..%2F..", "ledger?name=EXP-../x",
                "world?source=EXP-004/../x&key=a", "world?source=..&key=a"):
        assert client.get(H + url).status_code == 404, url


def test_every_statement_names_a_public_file(client):
    data = client.get(H + "research").json()
    files = research_view.public_files()
    assert {e["id"] for e in data["experiments"]} >= {"EXP-002", "EXP-003", "EXP-004"}

    def walk(value):
        if isinstance(value, dict):
            if "source" in value:
                assert value["source"] in files, value["source"]
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(data)
    for name in ("004-results.csv", "tasks.toml", "candidates/density-4096.md"):
        assert client.get(H + "file", params=dict(name=name)).status_code == 200


def test_five_questions_of_published_results(client):
    data = client.get(H + "research").json()
    for item in data["experiments"]:
        if item["status"] == "published":
            assert [q["question"] for q in item["questions"]] == list(research_view.QUESTIONS)
            if item["id"] != "EXP-002":
                assert all(q["answers"] for q in item["questions"]), item["id"]
    assert [q["question"] for q in data["example"]] == list(research_view.QUESTIONS)
    four = next(e for e in data["experiments"] if e["id"] == "EXP-004")
    table = list(csv.DictReader((observatory.DOCS / "004-results.csv").open(encoding="utf-8")))
    assert four["counts"]["cases"] == len(table)
    assert {l["level"]: l["detected"] for l in four["counts"]["levels"]} == {
        level: sum(bool(r["first_repeat"]) for r in table if r["level"] == level)
        for level in ("small", "flat", "base")}
    assert data["work"]["total"] > data["work"]["done"] > 0


def test_resources_are_measured_and_show_no_command_lines(client, tmp_path):
    ledger(tmp_path, observed=1)
    (tmp_path / "exp004" / "pause").touch()
    data = client.get(H + "resources").json()
    assert data["paused"] == ["EXP-004"] and data["ledgers"][0]["observed"] == 1
    assert data["memory_total"] > data["memory_free"] > 0
    assert all(set(p) == {"pid", "module", "phase", "observer", "cpu_s", "rss"}
               for p in data["processes"])


def test_every_verdict_word_has_a_translation():
    """The frozen programs choose the words. The page must not show one it does not know."""
    root = observatory.DOCS.parents[1]
    page = (root / "web/src/research.tsx").read_text(encoding="utf-8")
    words = {"supported", "contradicted", "undecided", "not_computed", "depends_on_time_step"}
    frozen = "".join(p.read_text(encoding="utf-8") for p in (root / "lab").glob("exp*_analysis.py"))
    for word in words:
        assert f'"{word}"' in frozen and f'{word}:"' in page
