"""Short-window reference runner. Recover committed positions by exact replay."""
from dataclasses import dataclass
from itertools import islice

import numpy as np

from .engine import replay, stepper
from .plans import advance, latest, read_plan


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    frames: tuple[bytes, ...]
    last_activity: float | None


def run_windows(db, job, *, chunk_size=32):
    """Yield inclusive committed chunks. Consecutive chunks share one boundary."""
    if type(chunk_size) is not int or not 1 <= chunk_size <= 32:
        raise ValueError("Expected a chunk size from 1 to 32")
    spec, plan = read_plan(db, job)
    run = latest(db, job)
    world = spec.to_world()
    tail = list(islice(replay(world, run.tick), max(0, run.tick - 1), None))
    state = tail[-1]
    if run.tick == plan.end:
        activity = None if not run.tick else float(np.mean(state != tail[-2]))
        yield Window(run.tick, run.tick, (state.tobytes(),), activity)
        return
    step = stepper(world)
    while run.tick < plan.end:
        start = run.tick
        stop = min(plan.end, start + chunk_size)
        frames = [state.tobytes()]
        for _ in range(start, stop):
            previous = state
            state = step(previous)
            frames.append(state.tobytes())
        activity = float(np.mean(previous != state))
        run = advance(db, run, tick=stop)
        yield Window(start, stop, tuple(frames), activity)
