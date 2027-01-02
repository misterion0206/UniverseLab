"""Every world family through the same path: proposal, schedule, run, loss, resume, verification,
cost, history and export. Expected states come from programs that do not import the engine."""
from contextlib import closing
import json
import sqlite3

import numpy as np
import pytest

from lab import archive_reader, batch, checkpoints as cp, field, graph, plans, retention, scheduler
from lab import selection, trace, volume, worlds, writer
from lab.density import DensityWorld
from lab.exp003 import pilot_initial
from lab.field import UNIT, FieldWorld
from lab.graph import GraphWorld
from lab.volume import VolumeWorld
from lab.windows import run_windows
from lab.world_spec import WorldSpec
from reference import field_reference, graph_reference, universe_pilot, volume_reference

END, TOLERANCE = 70, 1e-3
PROPOSALS = {
    "2D": {"rule": "B3/S23"},
    "3D": {"family": volume.FAMILY, "rule": "3D:B5/S4,5"},
    "field": {"family": field.FAMILY, "feed": 37_000, "kill": 60_000},
    "graph": {"family": graph.FAMILY, "rule": "G:B2,3/S2,3,5", "topology": "rewired"},
}
SPECS = {
    "2D": WorldSpec("B3/S23", 9), "2D density": DensityWorld("B3/S23", 9, 2**28),
    "3D": VolumeWorld("3D:B5/S4,5", 9, 2**30, (5, 6, 7)),
    "field": FieldWorld(160_000, 80_000, 37_000, 60_000, 9, 4, shape_yx=(12, 12), grain=4),
    "graph": GraphWorld("G:B2,3/S2,3,5", 9, "random", (54,), 11),
    "graph hidden": GraphWorld("G:B2,3/S2,3,5", 9, "rewired", (6, 9), 11, 1),
}


def counts(rule, separator=None):
    return [[int(n) for n in (part[1:].split(separator) if separator else part[1:]) if n]
            for part in rule.split(":")[-1].split("/")]


def outside(world, end):
    """States of the same world from a separate program, as arrays."""
    if isinstance(world, FieldWorld):
        flat = field_reference.initial(world.seed, world.shape_yx, world.grain)
        around = field_reference.neighbours(world.shape_yx)
        real = [p / UNIT for p in (world.diffusion_u, world.diffusion_v, world.feed, world.kill)]
        step = lambda a: field_reference.advance(a, around, real, world.substeps)
        state, form = flat, lambda a: a.reshape(world.shape)
    elif isinstance(world, GraphWorld):
        network = graph_reference.network(world.topology, world.sizes, world.topology_seed)
        born, survive = counts(world.rule, ",")
        step = lambda a: graph_reference.advance(a, network, born, survive, world.memory)
        state = graph_reference.initial(world.seed, world.cutoff, *world.shape[::-1])
        form = lambda a: np.array(a, dtype=np.uint8)
    elif isinstance(world, VolumeWorld):
        around = volume_reference.neighbours(world.shape_zyx)
        born, survive = counts(world.rule, ",")
        step = lambda a: volume_reference.advance(a, around, born, survive)
        state = volume_reference.initial(world.seed, world.cutoff, world.shape_zyx)
        form = lambda a: a.reshape(world.shape_zyx)
    else:
        lut = universe_pilot.lookup(world.rule)
        step = lambda a: universe_pilot.advance(a, lut)
        state, form = pilot_initial(world.seed, getattr(world, "cutoff", 1202590843)), lambda a: a
    yield form(state)
    for _ in range(end):
        state = step(state)
        yield form(state)


def agree(world, raw, expected):
    """Bit for bit, or within the registered tolerance for the one family that only has that."""
    law = worlds.law(world)
    mine = law.decode(raw)
    return (mine.tobytes() == expected.tobytes() if law.grade == "bitwise"
            else float(np.abs(mine - expected).max()) <= TOLERANCE)


def submit(db, key, proposal):
    with db:
        selection.propose(db, key, experiment="families", hypothesis="H", source="test",
                          proposal=proposal, cost_cpu_ms=1)
        selection.choose(db, key, "initial", policy="fixed", visible_tick=0, features={},
                         probability=1, action="select", reason="test")


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "RESERVE", 0)
    with closing(sqlite3.connect(tmp_path / "runs.db")) as conn:
        cp.initialize(conn)
        selection.initialize(conn)
        archive_reader.initialize(conn)
        yield conn


@pytest.mark.parametrize("name", list(PROPOSALS))
def test_proposal_schedule_loss_resume_history(db, tmp_path, name):
    submit(db, "a", PROPOSALS[name])
    run, = scheduler.schedule(db, ["a"], plans.ObservationPlan(END))
    world = plans.read_plan(db, "a")[0]
    expected = list(outside(world, END))
    with writer.hold(db) as lease:
        for _ in range(2):
            run = cp.commit_chunk(db, run, lease=lease)
    newest = db.execute("SELECT digest FROM checkpoints ORDER BY tick DESC").fetchone()[0]
    (cp.directory(db) / (newest + ".bin")).write_bytes(b"broken")
    back = cp.recover(db, "a")
    assert (back.base, back.run.tick) == (32, 64) and agree(world, back.state, expected[64])
    with writer.hold(db) as lease:
        assert cp.commit_chunk(db, back.run, lease=lease).tick == END
    size, active = db.execute("SELECT length(digest),active FROM retention WHERE tick=?", (END,)).fetchone()
    visible = expected[END][0] if name == "graph" else expected[END]
    assert size == 64 and active == (None if name == "field" else int(visible.sum()))
    before = (tmp_path / "runs.db").read_bytes()
    with archive_reader.open_history(tmp_path) as history:
        frames = sum((archive_reader.frames(history, "a", i, min(END + 1, i + 32))
                      for i in range(0, END + 1, 32)), ())
    assert len(frames) == END + 1 and all(agree(world, f, e) for f, e in zip(frames, expected))
    assert (tmp_path / "runs.db").read_bytes() == before


@pytest.mark.parametrize("name", list(PROPOSALS))
def test_reconstruction_tier_and_windows(db, monkeypatch, name):
    for key in "ab":
        submit(db, key, PROPOSALS[name])
        scheduler.schedule(db, [key], plans.ObservationPlan(33))
    monkeypatch.setattr(retention, "available", lambda root: retention.METADATA)
    with writer.hold(db) as lease:
        cp.commit_chunk(db, plans.latest(db, "a"), lease=lease)
    assert db.execute("SELECT tier,verified FROM retention").fetchone() == ("B", 1)
    assert cp.recover(db, "a").base == 0
    world = plans.read_plan(db, "b")[0]
    first, last = run_windows(db, "b")
    assert all(agree(world, f, e) for f, e in
               zip(first.frames + last.frames[1:], outside(world, 33), strict=True))


@pytest.mark.parametrize("bad", [
    {"family": field.FAMILY, "rule": "B3/S23"}, {"family": field.FAMILY, "feed": 0.037, "kill": 1},
    {"family": field.FAMILY, "feed": True, "kill": 1}, {"family": field.FAMILY, "feed": -1, "kill": 1},
    {"family": field.FAMILY, "feed": 1, "kill": 1, "seed": 5},
    {"family": field.FAMILY, "feed": 1, "kill": 1, "grain": 48},
    {"family": graph.FAMILY, "rule": "G:B3/S2"}, {"family": graph.FAMILY, "rule": "G:B3/S2", "topology": "star"},
    {"family": graph.FAMILY, "rule": "B3/S2", "topology": "random"},
    {"family": graph.FAMILY, "rule": "G:B3/S2", "topology": ["random"]},
    {"family": graph.FAMILY, "rule": "G:B3/S2", "topology": "random", "topology_seed": 4}])
def test_a_proposal_can_set_neither_seed_nor_start(bad):
    for good in PROPOSALS.values():
        scheduler.validate(good)
    with pytest.raises(ValueError, match="rule"):
        scheduler.validate(bad)


def test_pair_shares_start_and_network(db):
    for key, rule in (("a", "G:B3/S2,3"), ("b", "G:B2/S2,3")):
        submit(db, key, dict(PROPOSALS["graph"], rule=rule))
    scheduler.schedule(db, ["a", "b"], plans.ObservationPlan(8))
    a, b = (plans.read_plan(db, key)[0] for key in "ab")
    assert (a.seed, a.topology_seed) == (b.seed, b.topology_seed) and a.world_id != b.world_id


# ---- the batch ledger, with a stop in the middle ----

def observe(row, guard):
    law = worlds.law(row["spec"])
    if law.grade == "bitwise":
        return trace.measure(law, guard, END)
    *_, last = worlds.replay(law, END)
    guard()
    raw = law.encode(last)
    return dict(world=law.spec.world_id, stream_sha256=trace.sha256(raw).hexdigest()), raw


def verify(row, record, stream, guard):
    world, states = row["spec"], outside(row["spec"], END)
    if isinstance(world, FieldWorld):
        *_, last = states
        if not agree(world, stream, last):
            raise ValueError("Independent solution differs")
        return dict(frames=1)
    return dict(frames=trace.verify(states, record, stream, guard, worlds.law(world).active))


def check(row, record, stream):
    if record["world"] != row["spec"].world_id:
        raise ValueError("Damaged observation")


def test_one_ledger_runs_stops_resumes_and_charges_every_family(tmp_path, monkeypatch):
    for name, value in (("lower_priority", None), ("pressure", None), ("peak_memory", 1)):
        monkeypatch.setattr(batch, name, lambda *a, v=value: v)
    monkeypatch.setattr(batch, "SETTLE", 0)
    monkeypatch.setattr(batch, "preflight", lambda e: (e.cases(), "test"))
    monkeypatch.setattr(batch, "design_digest", lambda e: "test")
    rows = [dict(key=name, spec=spec) for name, spec in SPECS.items()]
    stop = {"at": "field"}

    def interrupted(row, guard):
        if row["key"] == stop["at"]:
            stop["at"] = None
            raise batch.Stopped("Paused")
        return observe(row, guard)

    experiment = batch.Experiment(
        name="families", design="none", required=("none",), cases=lambda: rows, observe=interrupted,
        check=check, verify=verify, budget=batch.Budget(100, 100, 20, 20))
    with pytest.raises(batch.Stopped):
        batch.run(experiment, tmp_path, "observe")
    batch.run(experiment, tmp_path, "observe")
    batch.run(experiment, tmp_path, "verify")
    with batch.connect(tmp_path) as db:
        records = batch.verified(db, experiment, rows)
        costs = {row["key"]: batch.costs(db, row["key"], "test") for row in rows}
    assert all(records.values()) and all(c["status"] == "done" for c in costs.values())
    assert {k for k, c in costs.items() if c["observe_attempts"] == 2} == {"field"}
    assert "cycle" not in records["field"]  # No exact cycle is claimed for a tolerance family.


def test_hidden_layer_is_verified_as_part_of_the_state():
    spec = SPECS["graph hidden"]
    law, states = worlds.law(spec), list(outside(spec, END))
    record, stream = trace.measure(law, lambda: None, END)
    assert record["initial_on"] == int(states[0][0].sum()) != int(states[0].sum())
    assert trace.verify(states, record, stream, lambda: None, law.active) == END + 1
    changed = [state.copy() for state in states]
    changed[40][1, 0] ^= 1  # Invisible in any picture of the visible layer.
    with pytest.raises(ValueError, match="differs at 40"):
        trace.verify(changed, record, stream, lambda: None, law.active)
