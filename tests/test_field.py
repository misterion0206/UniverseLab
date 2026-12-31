"""Field family: identity, equation, step size, precision and the shared storage path."""
from contextlib import closing
import json
import sqlite3

import numpy as np
import pytest

from lab import checkpoints as cp, plans, trace, worlds, writer
from lab.field import FieldWorld, UNIT, stepper
from lab.field_calibration import CHOSEN, gap, order
from reference import field_reference as ref

SMALL = FieldWorld(160_000, 80_000, 35_000, 60_000, 7, 4, shape_yx=(6, 9), grain=3)
REAL = [getattr(SMALL, n) / UNIT for n in ("diffusion_u", "diffusion_v", "feed", "kill")]


def run(world, ticks):
    return list(worlds.replay(worlds.law(world), ticks))


def test_identity_is_canonical_and_pinned():
    assert worlds.load(SMALL.to_bytes()) == SMALL
    assert SMALL.world_id == (
        "1b1c4b50725f249f47b69b2435ce488be582d778a974e988fbe54c944b8569e6")
    changes = (lambda d: d.update(engine="field-2"), lambda d: d.update(extra=1),
               lambda d: d.update(dtype="float16"), lambda d: d.update(substeps=4.0),
               lambda d: d.update(integrator="euler"), lambda d: d.pop("seed"),
               lambda d: d["parameters_millionths"].update(feed=0.035),
               lambda d: d["initialization"].update(grain=True), lambda d: d.update(schema=2))
    for change in changes:
        document = json.loads(SMALL.to_bytes())
        change(document)
        with pytest.raises(ValueError):
            worlds.load(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())


@pytest.mark.parametrize("change", [dict(substeps=0), dict(grain=2), dict(shape_yx=(2, 9)), dict(seed=0),
                                    dict(diffusion_u=UNIT, substeps=2), dict(feed=-1)])
def test_invalid_or_unstable_settings_are_refused(change):
    settings = dict(diffusion_u=160_000, diffusion_v=80_000, feed=0, kill=0, seed=1,
                    substeps=4, shape_yx=(6, 9), grain=3)
    FieldWorld(**settings)
    with pytest.raises(ValueError):
        FieldWorld(**{**settings, **change})


def test_start_and_equation_match_the_independent_reference():
    shape, around = SMALL.shape_yx, ref.neighbours(SMALL.shape_yx)
    start = ref.initial(SMALL.seed, shape, SMALL.grain)
    assert SMALL.initial().tobytes() == start.tobytes()
    assert len(np.unique(start)) == 12  # 2 x 3 blocks in each of two species.
    assert gap(ref.rates(start, around, *REAL), ref.scalar_rates(start, shape, *REAL)) < 1e-15
    fine = FieldWorld(160_000, 80_000, 35_000, 60_000, 7, 32, shape_yx=shape, grain=3)
    other, wrong, closed = start, start, ref.neighbours(shape, wrap=False)
    for state in run(fine, 8)[1:]:
        other = ref.advance(other, around, REAL, 32)
        wrong = ref.advance(wrong, closed, REAL, 32)
        assert gap(other.reshape(state.shape), state) < 1e-8
    assert gap(wrong.reshape(state.shape), state) > 1e-3  # A closed border is noticed.


def test_halving_the_step_shows_the_order_of_the_integrator():
    finals = [run(FieldWorld(160_000, 80_000, 35_000, 60_000, 7, n, shape_yx=(24, 24), grain=4), 4)[-1]
              for n in (2, 4, 8, 16, 32)]
    errors = [gap(a, b) for a, b in zip(finals, finals[1:])]
    assert errors == sorted(errors, reverse=True) and 3.8 < order(errors) < 4.4
    assert not 3.8 < order([2.0**-n for n in range(4)]) < 4.4  # A first-order method fails.
    assert order([1e-14, 1e-15]) is None


def test_precision_is_kept_and_changes_the_values():
    low = FieldWorld(160_000, 80_000, 35_000, 60_000, 7, 4, "float32", (6, 9), 3)
    states = run(low, 16)
    assert {s.dtype.str for s in states} == {"<f4"} and low.world_id != SMALL.world_id
    assert 0 < gap(states[-1], run(SMALL, 16)[-1]) < 1e-4


def test_no_exact_cycle_and_no_quantized_or_broken_state():
    law = worlds.law(SMALL)
    with pytest.raises(ValueError, match="Exact cycles"):
        trace.measure(law, lambda: None, 8)
    state = law.initial()
    for bad in ((state * 255).astype(np.uint8), state.astype(np.float32), state[:1], state * np.nan):
        with pytest.raises(ValueError):
            law.encode(bad)
    assert law.active(state) is None
    # A picture with 256 levels can stand still while the real state still moves.
    calm = FieldWorld(160_000, 80_000, 35_000, 60_000, 7, 4, shape_yx=(6, 9))
    *_, before, after = run(calm, 400)
    assert np.array_equal((before * 255).round(), (after * 255).round())
    assert not np.array_equal(before, after)


def test_checkpoint_and_restart_keep_raw_values(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.retention, "RESERVE", 0)
    path, whole = tmp_path / "runs.db", [s.tobytes() for s in run(SMALL, 80)]
    with closing(sqlite3.connect(path)) as db:
        cp.initialize(db)
        plans.start(db, "field", SMALL, plans.ObservationPlan(80))
    for tick in (32, 64, 80):  # A new connection for every chunk, as after a restart.
        with closing(sqlite3.connect(path)) as db:
            cp.initialize(db)
            with writer.hold(db) as lease:
                cp.commit_chunk(db, plans.latest(db, "field"), lease=lease)
            recovered = cp.recover(db, "field")
            assert recovered.run.tick == tick and recovered.state == whole[tick]
    with closing(sqlite3.connect(path)) as db:
        newest = db.execute("SELECT digest FROM checkpoints ORDER BY tick DESC").fetchone()[0]
        (cp.directory(db) / (newest + ".bin")).write_bytes(b"broken")
        assert cp.recover(db, "field").state == whole[80]
