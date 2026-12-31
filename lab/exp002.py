"""Frozen EXP-002 v1 per-case measurement. Calling this module never starts a batch."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from .cycles import Cycle
from .engine import replay
from .sampler import encode
from .world_spec import WorldSpec

SHORT, LONG = 256, 4096
PANEL_SHA = "51e3ac62129b2941c32ab51975f6c5f6451510fa1a9b5df595d1e4ac4161c70d"
PANEL = Path(__file__).resolve().parents[1] / "docs/experiments/002-panel.json"


def frozen_cases(path=PANEL):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PANEL_SHA or raw != encode():
        raise ValueError("Panel differs from preregistration")
    return json.loads(raw)["cases"]


def measure(spec: WorldSpec, guard, *, digest=sha256):
    """Keep a fixed 4097-frame digest stream. Never use hashes alone to infer cycles."""
    world = spec.to_world()
    hits = {}
    evidence = bytearray()
    cycle = None
    verification_steps = 0
    for tick, state in enumerate(replay(world, LONG)):
        if tick % 32 == 0:
            guard()
        raw = state.tobytes()
        evidence.extend(sha256(raw).digest())
        if cycle is not None:
            continue
        key = digest(raw).digest()
        for prior in hits.get(key, ()):
            check = None
            for i, check in enumerate(replay(world, prior)):
                if i % 32 == 0:
                    guard()
            verification_steps += prior
            if check.tobytes() == raw:
                cycle = Cycle(tick, prior, tick-prior)
                break
        if cycle is None:
            hits.setdefault(key, []).append(tick)
    if len(evidence) != 32 * (LONG + 1):
        raise ValueError("Incomplete trajectory")
    record = dict(world=spec.world_id, actual_steps=LONG, inferred_steps=0,
                  verification_steps=verification_steps, cycle=asdict(cycle) if cycle else None,
                  repeated_short=cycle is not None and cycle.first_repeat <= SHORT,
                  repeated_long=cycle is not None, stream_sha256=sha256(evidence).hexdigest())
    return record, bytes(evidence)
