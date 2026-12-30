"""Read-only observation of a fixed set of binary cellular automata.
Python 3.10+ and NumPy. Offline. Run: python universe_pilot.py
Optional: python universe_pilot.py --csv observations.csv (creates a new file).
"""
import argparse
import csv
import hashlib
import sys
import random
import numpy as np

W, H, END = 128, 72, 256
RULES = ("B3/S23", "B36/S23", "B2/S", "B3/S12345")
SEEDS = range(1, 33)


def explore_rules():
    # Independent follow-up panel. No birth for zero neighbors.
    rng = random.Random(20261230)
    rules = []
    while len(rules) < 64:
        b, s = rng.randrange(1, 256), rng.randrange(512)
        rule = ("B" + "".join(str(i+1) for i in range(8) if b >> i & 1)
                + "/S" + "".join(str(i) for i in range(9) if s >> i & 1))
        if rule not in RULES and rule not in rules:
            rules.append(rule)
    return rules


def initial(seed):
    # xorshift32, unsigned. One draw per site, row-major.
    x = seed
    out = bytearray()
    for _ in range(H * W):
        x ^= (x << 13) & 0xffffffff
        x ^= x >> 17
        x ^= (x << 5) & 0xffffffff
        out.append(x < 1202590843)
    return np.frombuffer(out, dtype=np.uint8).reshape(H, W)


def lookup(rule):
    b, s = rule.split("/")
    return np.array([int(str(i) in part[1:]) for part in (b, s)
                     for i in range(9)], dtype=np.uint8)


def advance(a, table):
    row = np.roll(a, 1, -1) + a + np.roll(a, -1, -1)
    neighbors = np.roll(row, 1, -2) + row + np.roll(row, -1, -2) - a
    return table[neighbors + 9 * a]


def safety_checks():
    a = np.zeros((5, 5), dtype=np.uint8)
    a[2, 1:4] = 1
    t = lookup(RULES[0])
    assert np.array_equal(advance(a, t), a.T)
    assert np.array_equal(advance(a.T, t), a)
    assert np.array_equal(advance(np.roll(a, 2, 1), t), np.roll(a.T, 2, 1))
    assert not advance(a * 0, t).any()
    assert np.array_equal(advance(a, lookup("B/S012345678")), a)
    assert np.array_equal(advance(a, lookup("B012345678/S")), 1 - a)


def run(rule, start, seeds, panel):
    # The leading dimension batches independent worlds. All seeds run to step 256.
    a, table = start.copy(), lookup(rule)
    history = []
    marks = {}
    tail = []
    for tick in range(1, END + 1):
        next_a = advance(a, table)
        history.append(np.count_nonzero(a != next_a, axis=(1, 2)))
        a = next_a
        if END - 16 <= tick < END:
            tail.append(a.copy())
        if tick in (64, 256):
            marks[tick] = [hashlib.sha256(frame.tobytes()).hexdigest() for frame in a]
    counts = np.array(history)
    for j, seed in enumerate(seeds):
        early = int(counts[48:64, j].sum())
        late = int(counts[240:256, j].sum())
        period = next((lag for lag in range(1, 17)
                       if np.array_equal(a[j], tail[-lag][j])), None)
        yield dict(period_up_to_16_at_256=period, panel=panel, rule=rule, seed=seed, changes_49_64=early,
                   changes_241_256=late, early_below_5pct=early*20 < W*H*16,
                   late_at_least_5pct=late*20 >= W*H*16,
                   final_active=int(a[j].sum()), sha256_t64=marks[64][j],
                   sha256_t256=marks[256][j])


def find_repeat(rule, seed, limit=END):
    a = initial(seed)
    table = lookup(rule)
    seen = {}
    for tick in range(limit + 1):
        key = np.packbits(a).tobytes()
        if key in seen:
            return seen[key], tick - seen[key]
        seen[key] = tick
        a = advance(a, table)
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="new file only, will not overwrite")
    args = parser.parse_args()
    safety_checks()
    start = np.stack([initial(seed) for seed in SEEDS])
    rows = [row for rule in RULES for row in run(rule, start, SEEDS, "pilot")]
    new_seeds = range(33, 41)
    sample = np.stack([initial(seed) for seed in new_seeds])
    rows += [r for rule in explore_rules() for r in run(rule, sample, new_seeds, "followup")]
    print("Python", sys.version.split()[0], "NumPy", np.__version__)
    print("rule  runs  early_below_5pct  later_crossing_5pct")
    for rule in (*RULES, "pilot", "followup", "all"):
        group = [r for r in rows if rule == "all" or r["panel"] == rule or r["rule"] == rule]
        early = [r for r in group if r["early_below_5pct"]]
        late = [r for r in early if r["late_at_least_5pct"]]
        print(rule, len(group), len(early), len(late))
    for r in rows:
        if r["early_below_5pct"] and r["late_at_least_5pct"]:
            print(r["rule"], "seed", r["seed"], "early %.3f%% late %.3f%%" %
                  tuple(100*r[k]/(16*W*H) for k in ("changes_49_64", "changes_241_256")))
    quiet = [r for r in rows if r["early_below_5pct"]]
    print("Early quiet, changing at end:", sum(r["changes_241_256"] > 0 for r in quiet))
    print("Terminal periods among early quiet (None = not found up to lag 16):")
    from collections import Counter
    print(Counter(r["period_up_to_16_at_256"] for r in quiet))
    for r in rows:
        r["extra_check_start"] = r["extra_check_period"] = None
        if r["early_below_5pct"] and r["period_up_to_16_at_256"] is None:
            first, period = find_repeat(r["rule"], r["seed"])
            r["extra_check_start"], r["extra_check_period"] = first, period
            print("Full trace check", r["rule"], r["seed"], first, period)
    print("A changing site is not evidence of life, novelty, or intelligence.")
    if args.csv:
        with open(args.csv, "x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
