"""EXP-003 v1: density-only paired panel, measurement and analysis.

Importing or printing the panel never evaluates a formal world.
"""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import numpy as np

from .density import LEGACY_CUTOFF, DensityWorld
from .sampler import draw, panel as exp002_panel, population, unique
from reference import universe_pilot as pilot

END = 1024
STARTS = (2026123104, 2026123105, 2026123106)
CUTOFFS = {"low": 2**28, "base": LEGACY_CUTOFF, "high": 2**31}
PANEL = Path(__file__).resolve().parents[1] / "docs/experiments/003-panel.json"
# Pilot rules, never eligible for the formal panel.
CALIBRATION = (("B3/S23", 41001), ("B36/S23", 41002), ("B2/S", 41003), ("B3/S12345", 41004))


def panel():
    used = exp002_panel()["cases"]
    old_rules = {row["rule"] for row in used}
    old_seeds = {row["seed"] for row in used} | {seed for _, seed in CALIBRATION}
    eligible = [rule for rule in population() if rule not in old_rules]
    rules = [eligible[i] for i in unique(STARTS[0], len(eligible), 32)]
    seeds = [41 + i for i in unique(STARTS[1], 2**32 - 41, 8)]
    if old_seeds & set(seeds):
        raise ValueError("Seed already used")
    reference = Random(STARTS[2])
    cases = []
    for r, rule in enumerate(rules):
        position = draw(reference, len(seeds))
        for s, seed in enumerate(seeds):
            cases.append(dict(pair=f"R{r+1:02}-S{s+1}", rule=rule, seed=seed,
                              scalar_check=s == position))
    return dict(experiment="EXP-003", version=1, starts=list(STARTS), end=END,
                cutoffs=CUTOFFS, eligible=len(eligible), pairs=cases)


def encode():
    return (json.dumps(panel(), sort_keys=True, indent=2) + "\n").encode("ascii")


def measure(world, guard, *, end=END):
    """Exact comparison: the index holds packed full states, never only digests."""
    seen, cycle, stream = {}, None, bytearray()
    for tick, state in enumerate(world.replay(end)):
        if tick % 32 == 0:
            guard()
        stream.extend(sha256(state.tobytes()).digest())
        if tick == 0:
            initial_on = int(state.sum())
        if cycle is None:
            key = np.packbits(state).tobytes()
            if key in seen:
                cycle = dict(first_repeat=tick, entry=seen[key], period=tick - seen[key])
            else:
                seen[key] = tick
    return dict(world=world.world_id, actual_steps=end, initial_on=initial_on,
                final_on=int(state.sum()), repeated=cycle is not None, cycle=cycle,
                stream_sha256=sha256(stream).hexdigest()), bytes(stream)


def pilot_initial(seed, cutoff):
    """Pure Python generator, independent of the NumPy initial state."""
    out = bytearray()
    for _ in range(pilot.H * pilot.W):
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        out.append(seed < cutoff)
    return np.frombuffer(out, dtype=np.uint8).reshape(pilot.H, pilot.W)


def verify(world, record, stream, guard):
    """Replay with the pilot code, then test the cycle claim on states."""
    end = record["actual_steps"]
    if len(stream) != 32 * (end + 1) or sha256(stream).hexdigest() != record["stream_sha256"]:
        raise ValueError("Damaged digest stream")
    state, lut, states = pilot_initial(world.seed, world.cutoff), pilot.lookup(world.rule), []
    for tick in range(end + 1):
        if tick % 32 == 0:
            guard()
        if tick:
            state = pilot.advance(state, lut)
        raw = state.tobytes()
        if sha256(raw).digest() != stream[32 * tick:32 * (tick + 1)]:
            raise ValueError(f"Pilot mismatch at {tick}")
        states.append(np.packbits(state).tobytes())
    # Deterministic map: the first repeat is the count of distinct states.
    distinct = len(set(states))
    cycle = None
    if distinct <= end:
        entry = states.index(states[distinct])
        cycle = dict(first_repeat=distinct, entry=entry, period=distinct - entry)
    if cycle != record["cycle"] or record["repeated"] != (cycle is not None):
        raise ValueError("Cycle disagreement")
    return end + 1


def contrast(pairs, outcomes, level="low"):
    """Mean rule-level difference (level - base) in the count of repeated seeds.

    outcomes maps (pair, level) to True, False or None for a missing result.
    Support needs complete data and a positive sum after dropping any one rule or seed.
    """
    rules, seeds, missing = {}, {}, []
    for row in pairs:
        values = [outcomes.get((row["pair"], name)) for name in (level, "base")]
        if any(value not in (True, False) for value in values):
            missing.append(row["pair"])
            continue
        difference = int(values[0]) - int(values[1])
        rules[row["rule"]] = rules.get(row["rule"], 0) + difference
        seeds[row["seed"]] = seeds.get(row["seed"], 0) + difference
    total = sum(rules.values())
    complete = not missing and bool(pairs)
    return dict(level=level, complete=complete, missing=missing, by_rule=rules, by_seed=seeds,
                mean=total / len(rules) if complete else None,
                positive=sum(d > 0 for d in rules.values()),
                negative=sum(d < 0 for d in rules.values()),
                zero=sum(d == 0 for d in rules.values()),
                supported=(total > 0 and total > max(rules.values())
                           and total > max(seeds.values())) if complete else None)


def calibrate():
    rows = []
    for rule, seed in CALIBRATION:
        for level, cutoff in CUTOFFS.items():
            world = DensityWorld(rule, seed, cutoff)
            start = process_time()
            record, stream = measure(world, lambda: None)
            middle = process_time()
            verify(world, record, stream, lambda: None)
            rows.append(dict(rule=rule, seed=seed, level=level, observe_cpu_s=middle - start,
                             verify_cpu_s=process_time() - middle, **record))
    return rows


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["panel"]:
        sys.stdout.buffer.write(encode())
    elif sys.argv[1:] == ["calibrate"]:
        import platform
        import psutil

        process = psutil.Process()
        if sys.platform == "win32":
            process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        rows = calibrate()
        memory = process.memory_info()
        print(json.dumps(dict(purpose="calibration", python=platform.python_version(),
                              numpy=np.__version__, platform=sys.platform, end=END,
                              peak_wset=getattr(memory, "peak_wset", None),
                              cases=rows), indent=2))
    else:
        raise SystemExit("Use: python -m lab.exp003 panel|calibrate")
