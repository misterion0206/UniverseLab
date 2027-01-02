"""Exact recurrence of any bitwise-reproducible world. Same rule as the frozen exp003.measure."""
from hashlib import sha256

import numpy as np

from .worlds import replay


def measure(law, guard, end):
    """Compare whole states, never only digests, and keep one SHA-256 per step."""
    if law.grade != "bitwise":
        raise ValueError("Exact cycles need a bitwise-reproducible family")
    pack = np.packbits  # Bitwise families are binary so far.
    seen, cycle, stream = {}, None, bytearray()
    for tick, state in enumerate(replay(law, end)):
        if tick % 32 == 0:
            guard()
        raw = law.encode(state)
        stream.extend(sha256(raw).digest())
        if tick == 0:
            initial_on = law.active(state)
        if cycle is None:
            key = pack(state).tobytes()
            if key in seen:
                cycle = dict(first_repeat=tick, entry=seen[key], period=tick - seen[key])
            else:
                seen[key] = tick
    return dict(world=law.spec.world_id, actual_steps=end, initial_on=initial_on,
                final_on=law.active(state), repeated=cycle is not None, cycle=cycle,
                stream_sha256=sha256(stream).hexdigest()), bytes(stream)


def check(record, stream, world_id, end):
    """Structural check of stored evidence. Does not replay."""
    if (len(stream) != 32 * (end + 1) or record["actual_steps"] != end
            or sha256(stream).hexdigest() != record["stream_sha256"]
            or record["world"] != world_id):
        raise ValueError("Damaged observation")
    # The stream holds one digest per state, so it must imply the recorded cycle.
    _agree(record, _cycle([stream[i:i + 32] for i in range(0, len(stream), 32)]))


def _cycle(order):
    """First repeat of a deterministic map: the number of distinct states."""
    distinct = len(set(order))
    if distinct == len(order):
        return None
    entry = order.index(order[distinct])
    return dict(first_repeat=distinct, entry=entry, period=distinct - entry)


def _agree(record, cycle):
    if record["cycle"] != cycle or record["repeated"] is not (cycle is not None):
        raise ValueError("Cycle disagreement")


def verify(states, record, stream, guard, active=np.sum):
    """Compare an independent replay with the evidence. states yields uint8 arrays from step 0.

    active counts what the family calls active. A world with a hidden layer counts only the
    visible one, while digests and cycles always cover the complete state.
    """
    end, order = record["actual_steps"], []
    for tick, state in enumerate(states):
        if tick % 32 == 0:
            guard()
        raw = state.tobytes()
        if tick > end or sha256(raw).digest() != stream[32 * tick:32 * (tick + 1)]:
            raise ValueError(f"Independent replay differs at {tick}")
        order.append(np.packbits(state).tobytes())
        for name, when in (("initial_on", 0), ("final_on", end)):
            if tick == when and int(active(state)) != record[name]:
                raise ValueError(f"Active count differs at {tick}")
    if len(order) != end + 1:
        raise ValueError("Independent replay is incomplete")
    _agree(record, _cycle(order))
    return end + 1
