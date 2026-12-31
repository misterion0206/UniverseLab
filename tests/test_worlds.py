"""Shared interface: 2D and 3D worlds use the same planning, checkpoint and replay path."""
from contextlib import closing
import json
import sqlite3

import numpy as np
import pytest

from lab import archive_reader, checkpoints as cp, engine, plans, retention, scheduler, selection
from lab import volume, worlds, writer
from lab.density import DensityWorld
from lab.volume import VolumeWorld
from lab.windows import run_windows
from lab.world_spec import WorldSpec
from reference import universe_pilot, volume_reference as reference

RULE = "3D:B5/S4,5"
SMALL = VolumeWorld(RULE, 7, 2**30, (5, 6, 7))


def sets(rule):
    return [{int(n) for n in part[1:].split(",") if n} for part in rule.removeprefix("3D:").split("/")]


def reference_states(world, end):
    shape, rule = world.shape_zyx, sets(world.rule)
    state = reference.initial(world.seed, world.cutoff, shape)
    around = reference.neighbours(shape)
    yield state.tobytes()
    for _ in range(end):
        state = reference.advance(state, around, *rule)
        yield state.tobytes()


def pilot_states(world, end):
    state, lut = universe_pilot.initial(world.seed), universe_pilot.lookup(world.rule)
    yield state.tobytes()
    for _ in range(end):
        state = universe_pilot.advance(state, lut)
        yield state.tobytes()


def test_identities_are_pinned():
    grid = WorldSpec("B3/S23", 1)
    assert worlds.load(grid.to_bytes()) == grid
    dense = DensityWorld("B3/S23", 1, 2**31)
    assert worlds.load(dense.to_bytes()) == dense
    cube = VolumeWorld(RULE, 7)
    assert worlds.load(cube.to_bytes()) == cube
    assert cube.world_id == "2bbe96b0211b4daec961a47945d6801316ab1afd9fdc7deb67a6f6a8680ebd67"
    assert len({w.world_id for w in (grid, dense, cube, SMALL)}) == 4


@pytest.mark.parametrize("change", [
    lambda d: d.update(engine="volume-2"), lambda d: d.update(boundary="open"),
    lambda d: d.update(extra=1), lambda d: d.pop("dtype"), lambda d: d.update(schema=2),
    lambda d: d.update(family="unknown"), lambda d: d.pop("family"),
    lambda d: d.update(shape_zyx=[2, 20, 20]), lambda d: d.update(shape_zyx=[20.0, 20, 20]),
    lambda d: d.update(seed=True), lambda d: d.update(rule="3D:B0/S"),
    lambda d: d["initialization"].update(on_if_below=1), lambda d: d.update(family=["x"]),
])
def test_altered_documents_never_load_as_the_same_world(change):
    document = json.loads(SMALL.to_bytes())
    change(document)
    payload = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    try:
        assert worlds.load(payload).world_id != SMALL.world_id  # A valid but different world.
        assert document["initialization"]["on_if_below"] == 1
    except ValueError:
        pass
    with pytest.raises(ValueError):
        worlds.load(SMALL.to_bytes().replace(b",", b", ", 1))


@pytest.mark.parametrize("rule", ["3D:B5/S5,4", "3D:B05/S4", "3D:B5/S4,", "3D:B27/S", "3D:B0/S1", "3D:B5,5/S",
                                  "3D:B-1/S", "3D:5/4", "3D:B\u0665/S", "B3/S23", "B5/S4,5", ""])
def test_rejects_noncanonical_volume_rules(rule):
    with pytest.raises(ValueError):
        VolumeWorld(rule, 1)


def test_volume_matches_display_case_and_independent_reference():
    legacy = engine.replay(engine.World(engine.VOLUME, 7), 40)
    law = worlds.law(VolumeWorld(RULE, 7))
    for ours, display, other in zip(worlds.replay(law, 40), legacy,
                                    reference_states(VolumeWorld(RULE, 7), 40), strict=True):
        assert law.encode(ours) == display.tobytes() == other


@pytest.mark.parametrize("rule", [RULE, "3D:B4/S3,4,5", "3D:B26/S0,26", "3D:B1/S",
                                  "3D:B/S13,14,15,16,17,18"])
def test_unequal_sides_match_literal_cells(rule):
    """Whole path. Most of these die at once, so the next test covers the table itself."""
    world = VolumeWorld(rule, 11, 2**31, (3, 4, 5))
    raw = reference.initial(11, 2**31, world.shape_zyx).tobytes()
    states = list(worlds.replay(worlds.law(world), 6))
    for tick, state in enumerate(states):
        assert state.tobytes() == raw, tick
        raw = reference.scalar_advance(raw, world.shape_zyx, *sets(rule))


@pytest.mark.parametrize("shape", [(3, 4, 5), (5, 3, 4), (4, 5, 3), (3, 3, 3)])
def test_every_count_matches_literal_cells(shape):
    rng, reached, size = np.random.default_rng(1), set(), int(np.prod(shape))
    around = reference.neighbours(shape)
    # From one active cell to one empty cell, so that counts 0 to 26 all occur.
    for active in [*range(1, size), 1, 1, size - 1, size - 1]:
        flat = np.zeros(size, dtype=np.uint8)
        flat[rng.choice(size, active, replace=False)] = 1
        counts = np.append(flat, 0)[around].sum(axis=1)
        reached |= set(zip(flat.tolist(), counts.tolist()))
        born = sorted(rng.choice(np.arange(1, 27), 13, replace=False).tolist())
        survive = sorted(rng.choice(27, 13, replace=False).tolist())
        rule = f"3D:B{','.join(map(str, born))}/S{','.join(map(str, survive))}"
        ours = volume.step(flat.reshape(shape), volume.table(rule)).tobytes()
        assert ours == reference.scalar_advance(flat.tobytes(), shape, born, survive)
    assert {(0, n) for n in range(1, 27)} | {(1, n) for n in range(26)} <= reached


@pytest.mark.parametrize("rule", [RULE, "3D:B4/S3,4,5", "3D:B26/S0,26", "3D:B1/S"])
def test_whole_trajectory_reference_matches_listed_neighbours(rule):
    world = VolumeWorld(rule, 11, 2**30, (3, 5, 8))
    state = np.frombuffer(next(reference_states(world, 0)), np.uint8).reshape(world.shape_zyx)
    for expected in reference_states(world, 24):
        assert state.tobytes() == expected
        state = reference.roll_advance(state, *sets(rule))


def test_reference_detects_a_wrong_boundary():
    state = reference.initial(SMALL.seed, SMALL.cutoff, SMALL.shape_zyx)
    right, wrong = [reference.advance(state, reference.neighbours(SMALL.shape_zyx, wrap), *sets(RULE))
                    for wrap in (True, False)]
    assert not np.array_equal(right, wrong)
    assert next(iter(list(worlds.replay(worlds.law(SMALL), 1))[1:])).tobytes() == right.tobytes()


def test_state_codec_refuses_foreign_states():
    law = worlds.law(SMALL)
    raw = law.encode(law.initial())
    assert np.array_equal(law.decode(raw), law.initial())
    for bad in (raw[:-1], raw + b"\0", b"\2" + raw[1:]):
        with pytest.raises(ValueError):
            law.decode(bad)
    with pytest.raises(ValueError):
        law.encode(law.initial().astype(np.int64))
    with pytest.raises(ValueError):
        law.encode(law.initial().T)


@pytest.mark.parametrize("spec", [WorldSpec("B3/S23", 1), DensityWorld("B3/S23", 1, 2**31), SMALL])
def test_observer_cannot_write_into_the_evolution(spec):
    law = worlds.law(spec)
    expected = [law.encode(state) for state in worlds.replay(law, 4)]
    seen = []
    for state in worlds.replay(law, 4):
        seen.append(law.encode(state))
        with pytest.raises(ValueError, match="read-only"):
            state[...] = 1
        with pytest.raises(ValueError, match="WRITEABLE"):
            state.setflags(write=True)
    assert seen == expected


def test_a_rule_table_cannot_be_rewritten():
    with pytest.raises(ValueError, match="WRITEABLE"):
        volume.table(RULE).setflags(write=True)


def test_encoder_refuses_values_outside_the_family():
    law = worlds.law(SMALL)
    state = law.initial()
    state[0, 0, 0] = 2
    with pytest.raises(ValueError, match="domain"):
        law.encode(state)


def test_stored_identity_must_match_the_specification():
    with closing(sqlite3.connect(":memory:")) as db:
        plans.initialize(db)
        plans.start(db, "a", SMALL, plans.ObservationPlan(4))
        db.execute("DROP TRIGGER fixed_observations_UPDATE")
        db.execute("UPDATE observations SET world=?", (VolumeWorld(RULE, 8).world_id,))
        db.commit()
        with pytest.raises(ValueError, match="identity"):
            plans.read_plan(db, "a")


def submit(db, key, proposal):
    with db:
        selection.propose(db, key, experiment="shared", hypothesis="H", source="test",
                          proposal=proposal, cost_cpu_ms=1)
        selection.choose(db, key, "initial", policy="fixed", visible_tick=0, features={},
                         probability=1, action="select", reason="test")


@pytest.mark.parametrize("proposal,states", [
    ({"rule": "B3/S23"}, pilot_states),
    ({"family": worlds.GRID, "rule": "B36/S23"}, pilot_states),
    ({"family": volume.FAMILY, "rule": RULE}, reference_states),
])
def test_same_path_from_proposal_to_replay(tmp_path, monkeypatch, proposal, states):
    """Schedule, checkpoint, lose a file, resume and read back, against outside references."""
    monkeypatch.setattr(retention, "RESERVE", 0)
    path = tmp_path / "runs.db"
    with closing(sqlite3.connect(path)) as db:
        cp.initialize(db)
        selection.initialize(db)
        archive_reader.initialize(db)
        submit(db, "a", proposal)
        run, = scheduler.schedule(db, ["a"], plans.ObservationPlan(70))
        with writer.hold(db) as lease:
            run = cp.commit_chunk(db, run, lease=lease)
            run = cp.commit_chunk(db, run, lease=lease)
    expected = list(states(plans_world(path), 70))
    with closing(sqlite3.connect(path)) as db:
        cp.initialize(db)
        newest = db.execute("SELECT digest FROM checkpoints ORDER BY tick DESC").fetchone()[0]
        (cp.directory(db) / (newest + ".bin")).write_bytes(b"broken")
        recovered = cp.recover(db, "a")
        assert (recovered.base, recovered.run.tick) == (32, 64)
        assert recovered.state == expected[64]
        with writer.hold(db) as lease:
            assert cp.commit_chunk(db, recovered.run, lease=lease).tick == 70
        assert cp.recover(db, "a").state == expected[70]
        assert db.execute("SELECT active FROM retention WHERE tick=70").fetchone() == (sum(expected[70]),)
    with archive_reader.open_history(tmp_path) as db:
        parts = [archive_reader.frames(db, "a", i, min(71, i + 32)) for i in (0, 32, 64)]
    assert list(sum(parts, ())) == expected


def plans_world(path):
    with closing(sqlite3.connect(path)) as db:
        return plans.read_plan(db, "a")[0]


def test_reconstruction_tiers_apply_to_volumes(tmp_path, monkeypatch):
    with closing(sqlite3.connect(tmp_path / "runs.db")) as db:
        cp.initialize(db)
        selection.initialize(db)
        submit(db, "a", {"family": volume.FAMILY, "rule": RULE})
        run, = scheduler.schedule(db, ["a"], plans.ObservationPlan(32))
        monkeypatch.setattr(retention, "available", lambda root: retention.METADATA)
        with writer.hold(db) as lease:
            cp.commit_chunk(db, run, lease=lease)
        assert db.execute("SELECT tier,verified FROM retention").fetchone() == ("B", 1)
        assert cp.recover(db, "a").base == 0


def test_windows_and_mixed_pairs(tmp_path):
    with closing(sqlite3.connect(":memory:")) as db:
        plans.initialize(db)
        selection.initialize(db)
        submit(db, "cube", {"family": volume.FAMILY, "rule": RULE})
        submit(db, "other", {"family": volume.FAMILY, "rule": "3D:B4/S4"})
        submit(db, "flat", {"rule": "B3/S23"})
        for bad in ({"family": "unknown", "rule": "B3/S23"}, {"family": volume.FAMILY, "rule": "B3/S23"},
                    {"family": volume.FAMILY, "rule": RULE, "shape_zyx": [5, 5, 5]}):
            with pytest.raises(ValueError):
                scheduler.validate(bad)
        with pytest.raises(ValueError, match="share a family"):
            scheduler.schedule(db, ["cube", "flat"], plans.ObservationPlan(33))
        scheduler.schedule(db, ["cube", "other"], plans.ObservationPlan(33))
        world = plans.read_plan(db, "cube")[0]
        first, last = run_windows(db, "cube")
        assert first.frames + last.frames[1:] == tuple(reference_states(world, 33))
        assert plans.read_plan(db, "other")[0].seed == world.seed
