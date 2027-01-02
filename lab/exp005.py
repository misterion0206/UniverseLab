"""EXP-005 v1: does a coarser start leave more spatial structure in a field after 1024 ticks,
and does the answer survive halving the time step?

python -m lab.exp005 panel|calibrate SHARD
python -m lab.exp005 FOLDER observe|verify|status [PATIENCE_SECONDS]
Importing or printing the panel never evaluates a formal world.
"""
from functools import lru_cache
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
from random import Random
import sys
from time import process_time

import numpy as np

from . import batch
from .field import FieldWorld, UNIT, stepper
from .sampler import draw, unique
from reference import field_reference as ref

END, SETS, SEEDS = 1024, 64, 2
STARTS = (2026123151, 2026123152, 2026123153)  # Settings, seeds, positions of detailed checks.
GRAINS = {"coarse": 16, "fine": 4}
SHAPE, DIFFUSION = (48, 48), (160_000, 80_000)
FEEDS, OFFSETS = (25_000, 70_000), (-3_000, 2_500)  # Whole millionths, both ends included.
SUBSTEPS = (4, 8)               # Chosen step, halved step.
SNAPSHOTS = (0, 16, 64, 256, END)
STRUCTURE, TOLERANCE = 0.01, 1e-3
CONTROL_TICKS = 16
FRAME = 8 * 2 * SHAPE[0] * SHAPE[1]
CALIBRATION_START, SHARDS, CALIBRATION_SETS = 2026123150, 6, 32
DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"


def setting(index):
    """Feed and kill. An offset of 0 is where the uniform world gains or loses its second state."""
    width = OFFSETS[1] - OFFSETS[0] + 1
    feed, offset = FEEDS[0] + index // width, OFFSETS[0] + index % width
    return dict(feed=feed, kill=isqrt(250_000 * feed) - feed + offset, offset=offset)


POPULATION = (FEEDS[1] - FEEDS[0] + 1) * (OFFSETS[1] - OFFSETS[0] + 1)


def rows_for(chosen, seeds, positions, name):
    out = []
    for r, index in enumerate(chosen):
        position = draw(positions, SEEDS)
        for s in range(SEEDS):
            out += [dict(key=f"{name}{r+1:03}-S{s+1}-{level}", set=r + 1, **setting(index),
                         level=level, seed=next(seeds), detailed=s == position)
                    for level in GRAINS]
    return out


def calibration():
    chosen = unique(CALIBRATION_START, POPULATION, CALIBRATION_SETS)
    rng = Random(CALIBRATION_START)
    seeds = iter(lambda: rng.randrange(1, 2**32), 0)
    return chosen, rows_for(chosen, seeds, rng, "C")


def panel():
    used = set(calibration()[0])
    chosen = [i for i in unique(STARTS[0], POPULATION, SETS + len(used)) if i not in used][:SETS]
    seeds = (1 + i for i in unique(STARTS[1], 2**32 - 1, SETS * SEEDS * len(GRAINS)))
    return dict(experiment="EXP-005", version=1, starts=list(STARTS), end=END, shape_yx=SHAPE,
                diffusion=DIFFUSION, grains=GRAINS, substeps=SUBSTEPS, population=POPULATION,
                cases=rows_for(chosen, seeds, Random(STARTS[2]), "P"))


def encode():
    return (json.dumps(panel(), sort_keys=True, indent=1) + "\n").encode("ascii")


def cases():
    payload = (DOCS / "005-panel.json").read_bytes()
    if encode() != payload:
        raise ValueError("Panel cannot be rebuilt")
    return json.loads(payload)["cases"]


def world(row, substeps):
    return FieldWorld(*DIFFUSION, row["feed"], row["kill"], row["seed"], substeps,
                      shape_yx=SHAPE, grain=GRAINS[row["level"]])


def spread(state):
    """Spatial standard deviation of v. Zero for a uniform field."""
    return float(state[1].std())


def observe(row, guard):
    """Run both step sizes side by side. The stream keeps raw snapshots of both."""
    specs = [world(row, n) for n in SUBSTEPS]
    states, steps = [w.initial() for w in specs], [stepper(w) for w in specs]
    gap, split, kept, spreads = 0.0, None, [[], []], [[], []]
    for tick in range(END + 1):
        if tick:
            guard()
            states = [step(state) for step, state in zip(steps, states)]
            now = float(np.abs(states[0] - states[1]).max())
            if not np.isfinite(now):
                raise ValueError("Field left the finite range")
            gap = max(gap, now)
            if split is None and now > TOLERANCE:
                split = tick
        if tick in SNAPSHOTS:
            for i, state in enumerate(states):
                kept[i].append(state.astype("<f8").tobytes())
                spreads[i].append(spread(state))
    stream = b"".join(kept[0] + kept[1])
    return dict(worlds=[w.world_id for w in specs], actual_steps=END, halving_gap=gap,
                split_tick=split, spread=spreads,
                stream_sha256=sha256(stream).hexdigest()), stream


def snapshots(stream):
    if len(stream) != 2 * len(SNAPSHOTS) * FRAME:
        raise ValueError("Damaged snapshots")
    return np.frombuffer(stream, dtype="<f8").reshape(2, len(SNAPSHOTS), 2, *SHAPE)


def check(row, record, stream):
    frames = snapshots(stream)
    apart = float(np.abs(frames[0] - frames[1]).max())
    if (record["worlds"] != [world(row, n).world_id for n in SUBSTEPS]
            or record["actual_steps"] != END or not np.isfinite(frames).all()
            or record["spread"] != [[spread(f) for f in run] for run in frames]
            or not apart <= record["halving_gap"]
            or (record["split_tick"] is None) != (record["halving_gap"] <= TOLERANCE)):
        raise ValueError("Observation does not match its snapshots")


@lru_cache(maxsize=None)
def around(wrap):
    return ref.neighbours(SHAPE, wrap)


def replay(row, end, *, wrap=True, seed=None, kill=0):
    """Independent solution at the snapshot ticks. Shares no code with the engine."""
    flat = ref.initial(seed or row["seed"], SHAPE, GRAINS[row["level"]])
    real = [p / UNIT for p in (*DIFFUSION, row["feed"], row["kill"] + kill)]
    for tick in range(end + 1):
        if tick:
            flat = ref.advance(flat, around(wrap), real, SUBSTEPS[0])
        if tick in SNAPSHOTS:
            yield flat.reshape(2, *SHAPE)


def distances(states, frames, guard):
    """Largest cell difference at each snapshot. The one comparison used for right and wrong."""
    out = []
    for state, frame in zip(states, frames):
        guard()
        out.append(float(np.abs(state - frame).max()))
    return out


def verify(row, record, stream, guard):
    """The halved step must agree with the reference wherever the case claims cell accuracy."""
    frames = snapshots(stream)[1]
    last = []

    def seen():
        for state in replay(row, END):
            last[:] = [state]
            yield state

    gaps = distances(seen(), frames, guard)
    if len(gaps) != len(SNAPSHOTS):
        raise ValueError("Independent replay is incomplete")
    if record["split_tick"] is None and max(gaps) > TOLERANCE:
        raise ValueError(f"Independent solution differs by {max(gaps)}")
    report = dict(reference_gaps=gaps, reference_spread=spread(last[0]), controls=None)
    if row["detailed"]:
        start = ref.initial(row["seed"], SHAPE, GRAINS[row["level"]])
        real = [p / UNIT for p in (*DIFFUSION, row["feed"], row["kill"])]
        if np.abs(ref.scalar_rates(start, SHAPE, *real)
                  - ref.rates(start, around(True), *real)).max() > 1e-12:
            raise ValueError("Cell-by-cell rates differ")
        wrong = dict(open_boundary=dict(wrap=False), kill_plus=dict(kill=1000),
                     other_start=dict(seed=row["seed"] % (2**32 - 1) + 1))
        report["controls"] = {name: max(distances(replay(row, CONTROL_TICKS, **change), frames, guard))
                              for name, change in wrong.items()}
    return report


EXPERIMENT = batch.Experiment(
    name="EXP-005", design="docs/experiments/005.md",
    required=("docs/experiments/005-panel.json", "docs/experiments/005-calibration.json",
              "lab/exp005.py", "lab/exp005_analysis.py", "lab/exp004.py", "lab/exp004_analysis.py",
              "lab/batch.py", "lab/tables.py", "lab/field.py", "lab/engine.py", "lab/sampler.py",
              "lab/trace.py", "lab/worlds.py", "lab/graph.py", "lab/volume.py", "lab/density.py",
              "lab/world_spec.py", "lab/verify.py", "lab/__init__.py",
              "reference/field_reference.py", "reference/volume_reference.py"),
    cases=cases, observe=observe, check=check, verify=verify,
    budget=batch.Budget(cpu_s=2700, wall_s=7200, case_cpu_s=30, case_wall_s=120,
                        storage=160 * batch.MiB))


def calibrate(shard):
    """Excluded settings, for cost and sample size only. Shards can run side by side."""
    out = []
    for i, row in enumerate(calibration()[1]):
        if i % SHARDS != shard:
            continue
        begin = process_time()
        record, stream = observe(row, lambda: None)
        line = dict(row, spread=record["spread"], halving_gap=record["halving_gap"],
                    split_tick=record["split_tick"], observe_cpu_s=process_time() - begin)
        if row["detailed"]:
            begin = process_time()
            line.update(report=verify(row, record, stream, lambda: None),
                        verify_cpu_s=process_time() - begin)
        out.append(line)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["panel"]:
        sys.stdout.buffer.write(encode())
    elif sys.argv[1:2] == ["calibrate"]:
        batch.lower_priority()
        print(json.dumps(calibrate(int(sys.argv[2])), indent=1))
    else:
        batch.main(EXPERIMENT, sys.argv[1:])
