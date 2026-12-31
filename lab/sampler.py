"""EXP-002 v1 sampling only. No trajectories are simulated."""
import csv
from hashlib import sha256
import json
from random import Random

from .verify import REFERENCE

STARTS = (2026123101, 2026123102, 2026123103)


def population():
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    excluded = {r["rule"] for r in rows}
    if (len(rows) != 640 or len(excluded) != 68 or
            {int(r["seed"]) for r in rows} != set(range(1, 41))):
        raise ValueError("Changed pilot population")

    def digits(mask, offset):
        return "".join(str(i + offset) for i in range(mask.bit_length()) if mask & (1 << i))

    births = [digits(b, 1) for b in range(1, 256)]
    survives = [digits(s, 0) for s in range(512)]
    all_rules = [f"B{b}/S{s}" for b in births for s in survives]
    rules = [rule for rule in all_rules if rule not in excluded]
    if (len(all_rules), len(rules)) != (130560, 130492):
        raise ValueError("Unexpected eligible population")
    return rules


def draw(rng, size):
    while True:
        i = rng.getrandbits((size - 1).bit_length())
        if i < size:
            return i


def unique(start, size, count):
    if not 0 <= count <= size:
        raise ValueError("Impossible sample size")
    rng = Random(start)
    chosen = []
    while len(chosen) < count:
        i = draw(rng, size)
        if i not in chosen:
            chosen.append(i)
    return chosen


def panel():
    eligible = population()
    rules = [eligible[i] for i in unique(STARTS[0], len(eligible), 32)]
    seeds = [41 + i for i in unique(STARTS[1], 2**32 - 41, 8)]
    reference = Random(STARTS[2])
    cases = []
    for r, rule in enumerate(rules):
        position = draw(reference, len(seeds))
        for s, seed in enumerate(seeds):
            cases.append(dict(case=f"R{r+1:02}-S{s+1}", rule=rule, seed=seed,
                              scalar_check=s == position))
    return dict(experiment="EXP-002", sampler=1, starts=list(STARTS), engine="1",
                eligible=len(eligible), pilot_sha256=sha256(REFERENCE.read_bytes()).hexdigest(),
                cases=cases)


def encode():
    return (json.dumps(panel(), sort_keys=True, indent=2) + "\n").encode("ascii")


if __name__ == "__main__":
    import sys
    sys.stdout.buffer.write(encode())
