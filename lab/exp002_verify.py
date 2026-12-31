"""Independent EXP-002 verification against the historical pilot and literal cells."""
from hashlib import blake2b, sha256
from pathlib import Path
import sys

import numpy as np

from .calibration import scalar_step
from .exp002_batch import run
from reference import universe_pilot as pilot


def wrong_boundary(a, lut):
    """Negative control: zero-fill exterior instead of wrapping."""
    padded = np.pad(a, 1)
    count = sum(padded[i:i+72, j:j+128] for i in range(3) for j in range(3)
                if (i, j) != (1, 1))
    return lut[count + 9*a]


def verify(row, record, stream, guard):
    rule, seed = row["rule"], row["seed"]
    state, lut = pilot.initial(seed), pilot.lookup(rule)
    scalar = state.tobytes() if row["scalar_check"] else None
    wrong = wrong_boundary(state, lut) if scalar is not None else None
    differences = None
    index = {}
    cycle = None
    for tick in range(4097):
        if tick % 32 == 0:
            guard()
        if tick:
            state = pilot.advance(state, lut)
        raw = state.tobytes()
        if sha256(raw).digest() != stream[32*tick:32*(tick+1)]:
            raise ValueError(f"Pilot mismatch at {tick}")
        if scalar is not None and 0 < tick <= 256:
            scalar = scalar_step(scalar, rule)
            if scalar != raw:
                raise ValueError(f"Cell mismatch at {tick}")
            if tick == 1:
                differences = int(np.count_nonzero(wrong != state))
        if cycle is not None:
            continue
        key = blake2b(raw, digest_size=16).digest()
        for previous in index.get(key, ()):
            candidate = pilot.initial(seed)
            for i in range(previous):
                if i % 32 == 0:
                    guard()
                candidate = pilot.advance(candidate, lut)
            if np.array_equal(candidate, state):
                cycle = dict(entry=previous, first_repeat=tick, period=tick-previous)
                break
        if cycle is None:
            index.setdefault(key, []).append(tick)
    if record["cycle"] != cycle or record["repeated_long"] != bool(cycle):
        raise ValueError("Long-window disagreement")
    if record["repeated_short"] != bool(cycle and cycle["first_repeat"] <= 256):
        raise ValueError("Short-window disagreement")
    return dict(frames=4097, scalar_transitions=256 if scalar is not None else 0,
                wrong_boundary_cells=differences, cycle=cycle)


if __name__ == "__main__":
    run(Path(sys.argv[1]), phase="verify", verify=verify)
