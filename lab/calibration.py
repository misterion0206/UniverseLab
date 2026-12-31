"""Non-panel cost probes for EXP-002. No writes outside the temporary directory."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
import psutil

from .cycles import scan
from .engine import replay
from .world_spec import WorldSpec
from reference import universe_pilot as pilot

# These rules are excluded from formal sampling. None of these pairs is in EXP-001.
CASES = (("B3/S23", 41001), ("B36/S23", 41002), ("B2/S", 41003), ("B3/S12345", 41004))


def scalar_step(raw, rule):
    """Literal per-cell toroidal reference, independent of roll and the grid LUT."""
    if len(raw) != 72 * 128:
        raise ValueError("Expected a v1 grid")
    born, survive = rule.split("/")
    tests = tuple(tuple(int(str(n) in part) for n in range(9)) for part in (born, survive))
    output = bytearray(len(raw))
    for i, value in enumerate(raw):
        x = i % 128
        y = i // 128
        count = 0
        for r in ((y-1) % 72, y, (y+1) % 72):
            j = r * 128
            count += raw[j+(x-1) % 128] + raw[j+x] + raw[j+(x+1) % 128]
        output[i] = tests[value][count-value]
    return bytes(output)


def probe(rule, seed, *, end=4096, scalar_steps=16):
    if (rule, seed) not in CASES or not 1 <= scalar_steps <= end <= 4096:
        raise ValueError("Calibration cases only")
    spec = WorldSpec(rule, seed)
    world = spec.to_world()
    cpu = process_time()
    start = perf_counter()
    fingerprint = sha256()
    for a in replay(world, end):
        fingerprint.update(a.tobytes())
    forward = perf_counter() - start

    start = perf_counter()
    reference = sha256()
    state = pilot.initial(seed)
    table = pilot.lookup(rule)
    for tick in range(end + 1):
        if tick:
            state = pilot.advance(state, table)
        reference.update(state.tobytes())
    independent = perf_counter() - start
    if reference.digest() != fingerprint.digest():
        raise ValueError("Independent replay mismatch")

    start = perf_counter()
    raw = pilot.initial(seed).tobytes()
    for _ in range(scalar_steps):
        raw = scalar_step(raw, rule)
    scalar = perf_counter() - start
    if raw != list(replay(world, scalar_steps))[-1].tobytes():
        raise ValueError("Cell reference mismatch")

    start = perf_counter()
    indexed = scan(spec, end)
    index_time = perf_counter() - start
    with TemporaryDirectory() as folder:
        payload = b"".join(sha256(frame.tobytes()).digest() for frame in replay(world, end))
        start = perf_counter()
        path = Path(folder) / "stream.tmp"
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        final = path.with_suffix(".bin")
        path.replace(final)
        persisted = perf_counter() - start
        if final.read_bytes() != payload:
            raise ValueError("Storage verification failed")
        disk = final.stat().st_size
    return dict(rule=rule, seed=seed, end=end, scalar_steps=scalar_steps,
                forward_s=forward, independent_s=independent, scalar_s=scalar,
                indexed_s=index_time, index_bytes=indexed.index_bytes,
                indexed_end=indexed.cycle.first_repeat if indexed.cycle else end,
                stream_fsync_s=persisted, stream_bytes=disk, cpu_s=process_time()-cpu,
                trajectory_sha256=fingerprint.hexdigest())


def main():
    proc = psutil.Process()
    if sys.platform == "win32":
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start = perf_counter()
    rows = [probe(*case) for case in CASES]
    info = proc.memory_info()
    print(json.dumps(dict(purpose="calibration", python=platform.python_version(),
                          numpy=np.__version__, platform=sys.platform, cases=rows,
                          elapsed_s=perf_counter()-start, peak_wset=getattr(info, "peak_wset", None)),
                     indent=2))


if __name__ == "__main__":
    main()
