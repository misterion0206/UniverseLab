"""Fixed trial of lab/world_measure.py. Worlds here are calibration only, never a discovery.

python -m lab.world_controls known|drawn FIRST_SEED COUNT     labels as JSON, one file per part
python -m lab.world_controls judge KNOWN.json DRAWN.json      every condition of docs/descriptors/PROTOCOL-3.md
"""
from collections import Counter
import json
from random import Random
import sys
import time

from . import batch, world_measure as M
from .world_spec import WorldSpec

ACTIVE = ("B3/S23", "B36/S23", "B3678/S34678", "B368/S245", "B2/S")   # Known local structure.
DRAW = 2026124401      # Start for the drawn rules. Calibration used other starts.
FACTS = {"static", "periodic", "moving"}


def drawn(count):
    """Distinct rules, each birth and survival count kept with chance one half."""
    rng, out = Random(DRAW), []
    while len(out) < count:
        born, stay = ("".join(c for c in every if rng.getrandbits(1)) for every in ("12345678", "012345678"))
        rule = f"B{born}/S{stay}"
        if rule not in out and rule not in ACTIVE:
            out.append(rule)
    return out


def measured(rule, seed):
    while batch.pressure("."):
        time.sleep(5)
    clock = time.process_time()
    kept = M.record(WorldSpec(rule, seed))
    plain, mixed = M.describe(kept, seed), M.describe(M.scrambled(kept, seed), seed)
    return dict(rule=rule, seed=seed, label=plain["label"], scrambled=mixed["label"], returned=plain["returned"],
                mixed_returned=mixed["returned"], beyond=plain["beyond"], mixed_beyond=mixed["beyond"],
                cpu_s=time.process_time() - clock)


def judge(known, drawn_rows):
    rows, by = known + drawn_rows, {}
    for r in known:
        if r["label"] not in FACTS:
            by.setdefault(r["rule"], []).append(r["label"] == "structured")
    return {
        "1 known structure seen in 9 of 10 worlds of every rule": set(by) == set(ACTIVE) and all(
            sum(v) >= .9 * len(v) for v in by.values()),
        "2 scrambled copy never structured or moving": not any(
            r["scrambled"] in ("structured", "moving") for r in rows),
        "3 exact repeats survive scrambling": all(
            (r["label"] in ("static", "periodic")) == (r["scrambled"] in ("static", "periodic")) for r in rows),
    }


if __name__ == "__main__":
    batch.lower_priority()
    part, a, b = sys.argv[1:4]
    if part == "judge":
        parts = [json.load(open(name, encoding="utf-8")) for name in (a, b)]
        counts = {n: dict(Counter((f"{r['label']} -> {r['scrambled']}" for r in rows))) for n, rows in
                  zip(("known", "drawn"), parts)}
        print(json.dumps(dict(passed=judge(*parts), counts=counts), indent=1))
    elif part == "known":
        print(json.dumps([measured(rule, seed) for rule in ACTIVE for seed in range(int(a), int(a) + int(b))], indent=0))
    else:
        print(json.dumps([measured(rule, int(a) + i) for i, rule in enumerate(drawn(int(b)))], indent=0))
