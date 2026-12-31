"""EXP-004 v1: does the size of a 3D torus change how often exact repeats are detected?

python -m lab.exp004 panel|calibrate SHARD
python -m lab.exp004 FOLDER observe|verify|status [PATIENCE_SECONDS]
Importing or printing the panel never evaluates a formal world.
"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import process_time

import numpy as np

from . import batch, trace, worlds
from .sampler import draw, unique
from .volume import COUNTS, LEGACY_CUTOFF, VolumeWorld
from reference import volume_reference as ref

END, RULES, SEEDS = 1024, 288, 4
STARTS = (2026123111, 2026123112, 2026123113)  # Rules, seeds, positions of the detailed checks.
SHAPES = {"small": (8, 8, 8), "flat": (8, 16, 32), "base": (16, 16, 16)}
SCALAR_STEPS, CONTROL_STEPS = 4, 64
CALIBRATION_START, SHARDS, SHARD_RULES = 2026123110, 3, 80
DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"


def intervals(first):
    return [(a, b) for a in range(first, COUNTS) for b in range(a, COUNTS)]


def population():
    """Births on one unbroken range of counts. Survival on one such range, or never."""
    return [(b, s) for b in intervals(1) for s in [None, *intervals(0)]]


def rule(birth, survive):
    text = ["" if part is None else ",".join(map(str, range(part[0], part[1] + 1)))
            for part in (birth, survive)]
    return f"3D:B{text[0]}/S{text[1]}"


def counts(text):
    """Birth and survival counts, parsed without the engine."""
    return [[int(n) for n in part[1:].split(",") if n] for part in text[3:].split("/")]


def panel():
    """Every world has its own seed. Seeds never repeat, which is almost independent drawing."""
    seen = json.loads((DOCS / "004-calibration.json").read_text(encoding="ascii"))
    used = {row["rule"] for part in ("probe", "calibration") for row in seen[part]}
    eligible = [text for text in (rule(*pair) for pair in population()) if text not in used]
    rules = [eligible[i] for i in unique(STARTS[0], len(eligible), RULES)]
    seeds = iter([1 + i for i in unique(STARTS[1], 2**32 - 1, RULES * SEEDS * len(SHAPES))])
    reference, cases = Random(STARTS[2]), []
    for r, text in enumerate(rules):
        position = draw(reference, SEEDS)
        for s in range(SEEDS):
            cases += [dict(key=f"R{r+1:03}-S{s+1}-{level}", rule=text, level=level, seed=next(seeds),
                           detailed=s == position) for level in SHAPES]
    return dict(experiment="EXP-004", version=1, starts=list(STARTS), end=END, cutoff=LEGACY_CUTOFF,
                shapes_zyx=SHAPES, eligible=len(eligible), cases=cases)


def encode():
    return (json.dumps(panel(), sort_keys=True, indent=1) + "\n").encode("ascii")


def cases():
    payload = (DOCS / "004-panel.json").read_bytes()
    if encode() != payload:
        raise ValueError("Panel cannot be rebuilt")
    return json.loads(payload)["cases"]


def world(row):
    return VolumeWorld(row["rule"], row["seed"], shape_zyx=SHAPES[row["level"]])


def observe(row, guard):
    return trace.measure(worlds.law(world(row)), guard, END)


def check(row, record, stream):
    trace.check(record, stream, world(row).world_id, END)


@lru_cache(maxsize=None)
def around(shape, wrap=True):
    return ref.neighbours(shape, wrap)


def replay(start, table, born, survive, end):
    """Reference trajectory of flat states. Shares no transition or start code with the engine."""
    yield start
    for _ in range(end):
        start = ref.advance(start, table, born, survive)
        yield start


def toggled(values, count):
    return sorted(set(values) ^ {count})


def rejection(states, record, stream, guard):
    """Step at which the formal verifier refuses these states, or None if it accepts them all."""
    tick = -1

    def counted():
        nonlocal tick
        for state in states:
            tick += 1
            yield state
        tick = None  # Every state was accepted. At most the missing rest is refused.

    try:
        trace.verify(counted(), record, stream, guard)
    except ValueError:
        pass
    return tick


def controls(row, record, stream, guard):
    """First step at which a deliberately wrong replay is rejected. None means not told apart.

    A None is only accepted when the wrong replay really visits the same states.
    """
    shape, (born, survive) = SHAPES[row["level"]], counts(row["rule"])
    start, table = ref.initial(row["seed"], LEGACY_CUTOFF, shape), around(shape)
    edge = born[-1] + 1 if born[-1] + 1 < COUNTS else born[-1]
    wrong = dict(
        open_boundary=(start, around(shape, False), born, survive),
        birth_at_4=(start, table, toggled(born, 4), survive),    # A common count at the start.
        birth_edge=(start, table, toggled(born, edge), survive),  # One count beyond the range.
        other_start=(ref.initial(row["seed"] % (2**32 - 1) + 1, LEGACY_CUTOFF, shape),
                     table, born, survive))
    right = list(replay(start, table, born, survive, CONTROL_STEPS))
    out = {}
    for name, setup in wrong.items():
        states = list(replay(*setup, CONTROL_STEPS))
        rejected = rejection(states, record, stream, guard)
        differs = next((tick for tick, state in enumerate(states)
                        if not np.array_equal(state, right[tick])), None)
        if rejected != differs:
            raise ValueError(f"Control {name} disagrees with the states")
        out[name] = rejected
    return out


def verify(row, record, stream, guard):
    shape, (born, survive) = SHAPES[row["level"]], counts(row["rule"])
    start = ref.initial(row["seed"], LEGACY_CUTOFF, shape)
    report = dict(frames=trace.verify(replay(start, around(shape), born, survive, END),
                                      record, stream, guard), scalar_steps=0, controls=None)
    if row["detailed"]:
        state = start.tobytes()
        for tick in range(1, SCALAR_STEPS + 1):
            state = ref.scalar_advance(state, shape, born, survive)
            if sha256(state).digest() != stream[32 * tick:32 * (tick + 1)]:
                raise ValueError(f"Cell-by-cell replay differs at {tick}")
        report.update(scalar_steps=SCALAR_STEPS, controls=controls(row, record, stream, guard))
    return report


EXPERIMENT = batch.Experiment(
    name="EXP-004", design="docs/experiments/004.md",
    required=("docs/experiments/004-panel.json", "docs/experiments/004-calibration.json",
              "lab/exp004.py", "lab/exp004_analysis.py", "lab/batch.py", "lab/trace.py",
              "lab/worlds.py", "lab/volume.py", "lab/engine.py", "lab/density.py",
              "lab/world_spec.py", "lab/sampler.py", "reference/volume_reference.py"),
    cases=cases, observe=observe, check=check, verify=verify,
    budget=batch.Budget(cpu_s=1200, wall_s=7200, case_cpu_s=20, case_wall_s=120,
                        storage=256 * batch.MiB))


def calibrate(shard):
    """Excluded rules, for cost and sample size only. Shards can run side by side."""
    pairs, rng = population(), Random(CALIBRATION_START)
    chosen = unique(CALIBRATION_START, len(pairs), SHARDS * SHARD_RULES)
    seeds = iter([rng.randrange(1, 2**32) for _ in range(len(chosen) * SEEDS * len(SHAPES))])
    rows = []
    for index, i in enumerate(chosen):
        line = dict(rule=rule(*pairs[i]), first_repeat={k: [] for k in SHAPES},
                    observe_cpu_s={k: 0 for k in SHAPES})
        for _ in range(SEEDS):
            for level in SHAPES:
                row = dict(rule=line["rule"], seed=next(seeds), level=level)
                if index % SHARDS != shard:
                    continue
                begin = process_time()
                record, stream = observe(row, lambda: None)
                line["observe_cpu_s"][level] += process_time() - begin
                line["first_repeat"][level].append((record["cycle"] or {}).get("first_repeat"))
        if index % SHARDS == shard:
            if index < 4 * SHARDS:  # A few complete checks to estimate their cost.
                begin = process_time()
                report = verify(dict(row, detailed=True), record, stream, lambda: None)
                line.update(verify_cpu_s=process_time() - begin, report=report)
            rows.append(line)
    return rows


if __name__ == "__main__":
    if sys.argv[1:] == ["panel"]:
        sys.stdout.buffer.write(encode())
    elif sys.argv[1:2] == ["calibrate"]:
        batch.lower_priority()
        print(json.dumps(calibrate(int(sys.argv[2])), indent=1))
    else:
        batch.main(EXPERIMENT, sys.argv[1:])
