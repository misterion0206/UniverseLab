"""Shared runner against the frozen EXP-003 runner, on calibration worlds and 3D worlds."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import sqlite3

import pytest

from lab import batch, exp003_batch as frozen, trace, worlds
from lab.density import DensityWorld
from lab.exp003 import CALIBRATION, pilot_initial, verify as verify_2d
from lab.volume import VolumeWorld
from reference import universe_pilot as pilot, volume_reference as ref

PREFLIGHT = batch.preflight
END = 48
BUDGET = batch.Budget(cpu_s=100, wall_s=100, case_cpu_s=20, case_wall_s=20)
FLAT = frozen.cases([dict(pair=f"C{i}", rule=rule, seed=seed, scalar_check=False)
                     for i, (rule, seed) in enumerate(CALIBRATION[:2])])
# V0 dies out and repeats from step 47. V1 does not repeat within 48 steps.
CUBES = [dict(key="V0", rule="3D:B5/S4,5", seed=3, shape=(5, 6, 7)),
         dict(key="V1", rule="3D:B4/S", seed=8, shape=(6, 6, 6))]


def spec(row):
    if "shape" in row:
        return VolumeWorld(row["rule"], row["seed"], shape_zyx=row["shape"])
    return DensityWorld(row["rule"], row["seed"], row["cutoff"])


def reference(row):
    if "shape" not in row:
        state, lut = pilot_initial(row["seed"], row["cutoff"]), pilot.lookup(row["rule"])
        yield state
        for _ in range(END):
            state = pilot.advance(state, lut)
            yield state
        return
    around = ref.neighbours(row["shape"])
    born, survive = ([int(n) for n in part[1:].split(",") if n]
                     for part in row["rule"][3:].split("/"))
    state = ref.initial(row["seed"], spec(row).cutoff, row["shape"])
    yield state
    for _ in range(END):
        state = ref.advance(state, around, born, survive)
        yield state


def verify(row, record, stream, guard):
    if "shape" not in row:
        verify_2d(spec(row), record, stream, guard)  # The frozen check must agree as well.
    return dict(frames=trace.verify(reference(row), record, stream, guard))


def experiment(rows, **changes):
    return replace(batch.Experiment(
        name="test", design="none", required=("none",), cases=lambda: rows,
        observe=lambda row, guard: trace.measure(worlds.law(spec(row)), guard, END),
        check=lambda row, record, stream: trace.check(record, stream, spec(row).world_id, END),
        verify=verify, budget=BUDGET), **changes)


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    for module in (batch, frozen):
        monkeypatch.setattr(module, "lower_priority", lambda: None)
        monkeypatch.setattr(module, "pressure", lambda folder: None)
        monkeypatch.setattr(module, "peak_memory", lambda: 0)
    monkeypatch.setattr(batch, "SETTLE", 0)
    monkeypatch.setattr(batch, "preflight", lambda e: (e.cases(), "test-design"))
    monkeypatch.setattr(batch, "design_digest", lambda e: "test-design", raising=False)


def query(folder, sql, *values):
    with closing(sqlite3.connect(folder / "ledger.db")) as db, db:
        return db.execute(sql, values).fetchall()


def test_same_evidence_as_the_frozen_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(frozen, "preflight", lambda: (FLAT, "test-design"))
    monkeypatch.setattr(frozen, "END", END)
    for phase in ("observe", "verify"):
        frozen.run(tmp_path / "old", phase)
        batch.run(experiment(FLAT), tmp_path / "new", phase)
    sql = "SELECT key,record,stream FROM observations ORDER BY key"
    old, new = query(tmp_path / "old", sql), query(tmp_path / "new", sql)
    assert len(old) == 6 and old == new
    sql = "SELECT id,phase,key,status FROM attempts ORDER BY id"
    assert query(tmp_path / "old", sql) == query(tmp_path / "new", sql)


def test_volumes_stop_resume_and_count_once(tmp_path, monkeypatch):
    real, calls = trace.measure, []

    def interrupted(law, guard, end):
        calls.append(law.spec)
        if len(calls) == 2:
            (tmp_path / "pause").touch()
        return real(law, guard, end)

    monkeypatch.setattr(trace, "measure", interrupted)
    with pytest.raises(batch.Stopped, match="Paused"):
        batch.run(experiment(CUBES), tmp_path, "observe")
    assert query(tmp_path, "SELECT key FROM observations") == [("V0",)]
    (tmp_path / "pause").unlink()
    batch.run(experiment(CUBES), tmp_path, "observe")
    batch.run(experiment(CUBES), tmp_path, "observe")
    assert [c.rule for c in calls] == ["3D:B5/S4,5", "3D:B4/S", "3D:B4/S"]
    with batch.connect(tmp_path) as db:
        assert set(batch.verified(db, experiment(CUBES), CUBES).values()) == {None}
        assert batch.costs(db, "V1", "test-design")["status"] == "missing"
    batch.run(experiment(CUBES), tmp_path, "verify")
    with batch.connect(tmp_path) as db:
        records = batch.verified(db, experiment(CUBES), CUBES)
        assert all(r["actual_steps"] == END for r in records.values())
        cost = batch.costs(db, "V1", "test-design")
    assert (cost["status"], cost["observe_attempts"], cost["verify_attempts"]) == ("done", 2, 1)


def test_lost_process_is_charged_and_blocks_export(tmp_path):
    batch.run(experiment(CUBES), tmp_path, "observe")
    query(tmp_path, "UPDATE attempts SET status='running',cpu=NULL,elapsed=NULL WHERE key='V1'")
    query(tmp_path, "DELETE FROM observations WHERE key='V1'")
    with batch.connect(tmp_path) as db, pytest.raises(ValueError, match="Unreconciled"):
        batch.costs(db, "V1", "test-design")
    batch.run(experiment(CUBES), tmp_path, "observe")
    assert query(tmp_path, "SELECT cpu,elapsed FROM attempts WHERE status='lost'") == [(20, 20)]


@pytest.mark.parametrize("change,message", [
    (dict(cpu_s=0), "Time"), (dict(wall_s=0), "Time"), (dict(storage=0), "Storage"),
    (dict(case_cpu_s=0), "Case"), (dict(memory=0), "Memory")])
def test_budgets(tmp_path, change, message):
    with pytest.raises(batch.Stopped, match=message):
        batch.run(experiment(CUBES, budget=replace(BUDGET, **change)), tmp_path, "observe")
    assert query(tmp_path, "SELECT count(*) FROM observations") == [(0,)]


def test_yields_and_waits_no_longer_than_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "pressure", lambda folder: "CPU")
    with pytest.raises(batch.Stopped, match="Yielded to CPU"):
        batch.run(experiment(CUBES), tmp_path, "observe", patience=0, poll=0)
    assert query(tmp_path, "SELECT count(*) FROM observations") == [(0,)]


@pytest.mark.parametrize("sql,message", [
    ("UPDATE observations SET stream=x'FF' WHERE key='V0'", "Damaged"),
    ("UPDATE observations SET record=json_set(record,'$.world','x') WHERE key='V0'", "Damaged"),
    ("UPDATE observations SET record=json_set(record,'$.repeated',json('true'),'$.cycle',"
     "json('{\"first_repeat\":1,\"entry\":0,\"period\":1}')) WHERE key='V0'", "Cycle")])
def test_damage_and_false_claims_are_quarantined(tmp_path, sql, message):
    batch.run(experiment(CUBES), tmp_path, "observe")
    query(tmp_path, sql)
    with pytest.raises(ValueError, match=message):
        batch.run(experiment(CUBES), tmp_path, "verify")
    for phase in ("observe", "verify"):
        with pytest.raises(RuntimeError, match="Quarantined after V0"):
            batch.run(experiment(CUBES), tmp_path, phase)


@pytest.mark.parametrize("sql", [
    "UPDATE observations SET record=json_set(record,'$.repeated',json('false'),'$.cycle',NULL)",
    "UPDATE observations SET record=json_set(record,'$.initial_on',0)",
    "UPDATE observations SET record=json_set(record,'$.final_on',9999)",
    "UPDATE observations SET record=json_remove(record,'$.cycle')",
    "UPDATE observations SET record='[]'",
    "DELETE FROM observations", "DELETE FROM checks",
    "UPDATE checks SET evidence='x'",
    "UPDATE checks SET report='{}'"])
def test_evidence_changed_after_verification_is_never_exported(tmp_path, sql):
    batch.run(experiment(CUBES), tmp_path, "observe")
    batch.run(experiment(CUBES), tmp_path, "verify")
    with batch.connect(tmp_path) as db:
        assert batch.verified(db, experiment(CUBES), CUBES)["V0"]["repeated"]  # Not vacuous.
    query(tmp_path, sql + " WHERE key='V0'")
    with batch.connect(tmp_path) as db, pytest.raises(ValueError):
        batch.verified(db, experiment(CUBES), CUBES)


@pytest.mark.parametrize("change", [
    dict(repeated=False, cycle=None), dict(repeated=False), dict(cycle=None), dict(cycle={}),
    dict(cycle=dict(first_repeat=3, entry=1, period=2))])
def test_structure_check_finds_a_wrong_cycle_without_replay(change):
    record, stream = trace.measure(worlds.law(spec(CUBES[0])), lambda: None, END)
    world = spec(CUBES[0]).world_id
    trace.check(record, stream, world, END)
    with pytest.raises(ValueError, match="Cycle"):
        trace.check({**record, **change}, stream, world, END)


@pytest.mark.parametrize("change", [dict(initial_on=0), dict(final_on=9999)])
def test_replay_checks_counts(change):
    record, stream = trace.measure(worlds.law(spec(CUBES[0])), lambda: None, END)
    with pytest.raises(ValueError, match="count"):
        trace.verify(reference(CUBES[0]), {**record, **change}, stream, lambda: None)


@pytest.mark.parametrize("error, status", [
    (KeyError("x"), "failed"), (AssertionError("x"), "failed"), (OSError("x"), "stopped"),
    (MemoryError("x"), "stopped"), (KeyboardInterrupt(), "stopped"),
    (sqlite3.OperationalError("x"), "stopped"), (sqlite3.IntegrityError("x"), "failed"),
    (sqlite3.ProgrammingError("x"), "failed")])
def test_only_passing_trouble_is_retried(tmp_path, error, status):
    def broken(row, guard):
        raise error
    with pytest.raises(type(error)):
        batch.run(experiment(CUBES, observe=broken), tmp_path, "observe")
    assert query(tmp_path, "SELECT status FROM attempts WHERE phase='observe'") == [(status,)]


def test_verification_waits_for_every_observation(tmp_path):
    batch.run(experiment(CUBES), tmp_path, "observe")
    query(tmp_path, "DELETE FROM attempts WHERE phase='observe' AND key='V1'")
    query(tmp_path, "DELETE FROM observations WHERE key='V1'")
    with pytest.raises(batch.Stopped, match="Observe every case"):
        batch.run(experiment(CUBES), tmp_path, "verify")
    assert query(tmp_path, "SELECT count(*) FROM checks") == [(0,)]


def test_verification_does_not_start_when_evidence_is_gone(tmp_path):
    batch.run(experiment(CUBES), tmp_path, "observe")
    query(tmp_path, "DELETE FROM observations WHERE key='V1'")
    with pytest.raises(ValueError, match="Missing observation V1"):
        batch.run(experiment(CUBES), tmp_path, "verify")
    assert query(tmp_path, "SELECT count(*) FROM checks") == [(0,)]


def test_results_belong_to_one_design(tmp_path, monkeypatch):
    for phase in ("observe", "verify"):
        batch.run(experiment(CUBES), tmp_path, phase)
    monkeypatch.setattr(batch, "design_digest", lambda e: "changed")
    with batch.connect(tmp_path) as db, pytest.raises(ValueError, match="another design"):
        batch.verified(db, experiment(CUBES), CUBES)


@pytest.mark.parametrize("rows", [FLAT, CUBES])
def test_false_counts_are_caught_before_they_are_verified(tmp_path, rows):
    batch.run(experiment(rows), tmp_path, "observe")
    query(tmp_path, "UPDATE observations SET record=json_set(record,'$.final_on',-1)")
    with pytest.raises(ValueError, match="count"):
        batch.run(experiment(rows), tmp_path, "verify")


def test_counts_are_checked_without_any_step():
    law = worlds.law(spec(CUBES[0]))
    record, stream = trace.measure(law, lambda: None, 0)
    assert trace.verify([law.initial()], record, stream, lambda: None) == 1
    with pytest.raises(ValueError, match="count"):
        trace.verify([law.initial()], {**record, "final_on": -1}, stream, lambda: None)


def test_large_report_is_refused_before_it_is_stored(tmp_path):
    batch.run(experiment(CUBES), tmp_path, "observe")
    exp = experiment(CUBES, verify=lambda *a: dict(x="x" * 3 * batch.MiB),
                     budget=replace(BUDGET, storage=2 * batch.MiB))
    with pytest.raises(batch.Stopped, match="Storage"):
        batch.run(exp, tmp_path, "verify")
    assert query(tmp_path, "SELECT count(*) FROM checks") == [(0,)]


def test_interrupt_just_after_the_commit_keeps_the_case_done(tmp_path, monkeypatch):
    class Late(sqlite3.Connection):
        def __exit__(self, *args):
            done = args[0] is None and self.in_transaction and self.execute(
                "SELECT 1 FROM attempts WHERE status='done'").fetchone()
            result = super().__exit__(*args)
            if done:
                raise KeyboardInterrupt
            return result
    connect = sqlite3.connect
    monkeypatch.setattr(batch.sqlite3, "connect",
                        lambda *a, **k: connect(*a, **{"factory": Late, **k}))
    with pytest.raises(KeyboardInterrupt):
        batch.run(experiment(CUBES), tmp_path, "observe")
    monkeypatch.undo()
    assert query(tmp_path, "SELECT status FROM attempts WHERE phase='observe'") == [("done",)]


def test_a_lost_case_cannot_exceed_the_budget(tmp_path):
    with pytest.raises(batch.Stopped, match="Time"):
        batch.run(experiment(CUBES, budget=replace(BUDGET, cpu_s=19)), tmp_path, "observe")
    assert query(tmp_path, "SELECT count(*) FROM attempts WHERE phase='observe'") == [(0,)]


def test_large_evidence_is_refused_before_it_is_stored(tmp_path):
    exp = experiment(CUBES, observe=lambda row, guard: ({}, bytes(2 * batch.MiB)),
                     budget=replace(BUDGET, storage=2 * batch.MiB))
    with pytest.raises(batch.Stopped, match="Storage"):
        batch.run(exp, tmp_path, "observe")
    assert query(tmp_path, "SELECT count(*) FROM observations") == [(0,)]


def test_pressure_is_checked_before_the_first_case(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "pressure", lambda folder: "CPU")
    with pytest.raises(batch.Stopped, match="Yielded"):
        batch.run(experiment(CUBES), tmp_path, "observe", patience=0)
    with batch.connect(tmp_path) as db:
        stop, = batch.summary(db)["unfinished"]
    assert (stop["status"], stop["detail"]) == ("stopped", "observe: Yielded to CPU")
    assert query(tmp_path, "SELECT count(*) FROM observations") == [(0,)]


@pytest.mark.parametrize("patience, poll", [(float("nan"), 5), (float("inf"), 5), (-1, 5), (1, 0)])
def test_waiting_must_end(tmp_path, patience, poll):
    with pytest.raises(ValueError, match="patience"):
        batch.run(experiment(CUBES), tmp_path, "observe", patience=patience, poll=poll)


def test_wait_stops_at_the_limit(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr(batch, "sleep", slept.append)
    monkeypatch.setattr(batch, "pressure", lambda folder: "CPU")
    with pytest.raises(batch.Stopped, match="Yielded"):
        batch.run(experiment(CUBES), tmp_path, "observe", patience=7, poll=5)
    assert [s for s in slept if s] == [5, 2]


def test_other_design_and_second_writer(tmp_path, monkeypatch):
    with batch.exclusive(tmp_path), pytest.raises(RuntimeError, match="Another batch"):
        batch.run(experiment(CUBES), tmp_path, "observe")
    batch.run(experiment(CUBES), tmp_path, "observe")
    monkeypatch.setattr(batch, "preflight", lambda e: (e.cases(), "changed"))
    with pytest.raises(ValueError, match="another design"):
        batch.run(experiment(CUBES), tmp_path, "observe")


def test_no_exact_cycle_claim_without_bitwise_replay():
    law = replace(worlds.law(spec(CUBES[0])), grade="tolerance")
    with pytest.raises(ValueError, match="bitwise"):
        trace.measure(law, lambda: None, END)


def test_short_replay_is_not_accepted():
    record, stream = trace.measure(worlds.law(spec(CUBES[0])), lambda: None, END)
    states = list(reference(CUBES[0]))
    assert trace.verify(states, record, stream, lambda: None) == END + 1
    with pytest.raises(ValueError, match="incomplete"):
        trace.verify(states[:-1], record, stream, lambda: None)
    wrong = [s.copy() for s in states]
    wrong[20][3] ^= 1
    with pytest.raises(ValueError, match="differs at 20"):
        trace.verify(wrong, record, stream, lambda: None)


def test_freeze_must_be_complete_committed_and_unchanged(tmp_path, monkeypatch):
    code = b"print()\n"
    (tmp_path / "code.py").write_bytes(code)
    design, stored = tmp_path / "design.md", {}
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "git", lambda _, name: stored[name.removeprefix("HEAD:")])
    exp = experiment(CUBES, design="design.md", required=("code.py",),
                     platform=batch.environment())

    design.write_bytes(b"draft\n")
    with pytest.raises(ValueError, match="not frozen"):
        PREFLIGHT(exp)
    design.write_bytes(f"{sha256(code).hexdigest()}  code.py\n".encode())
    stored.update({"code.py": code, "design.md": b"draft\n"})
    with pytest.raises(ValueError, match="Uncommitted design.md"):
        PREFLIGHT(exp)
    stored["design.md"] = design.read_bytes()
    assert PREFLIGHT(exp) == (CUBES, sha256(design.read_bytes()).hexdigest())
    (tmp_path / "code.py").write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="Changed source"):
        PREFLIGHT(exp)
    with pytest.raises(RuntimeError, match="registered environment"):
        PREFLIGHT(replace(exp, platform=("other", "3.11", "0")))
