"""Independent full-table regression against the published pilot, including blank fields."""
import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .engine import END, H, W, World, grid_step, initial, table

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "universe_observations.csv"


def verify():
    by_rule = defaultdict(list)
    with REFERENCE.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_rule[row["rule"]].append(row)
    identities = {(r, item["seed"]) for r, group in by_rule.items() for item in group}
    if len(identities) != 640 or sum(map(len, by_rule.values())) != 640 or len(by_rule) != 68:
        raise ValueError("Unexpected corpus size or duplicate keys")
    errors = []
    for rule, rows in by_rule.items():
        batch = np.stack([initial(World(rule, int(r["seed"]))) for r in rows])
        frames = [batch]
        for _ in range(END):
            frames.append(grid_step(frames[-1], table(rule)))
        for j, row in enumerate(rows):
            def changes(start):
                return sum(np.count_nonzero(frames[i][j] != frames[i-1][j])
                           for i in range(start, start + 16))
            early, late = changes(49), changes(241)
            period = next((lag for lag in range(1, 17)
                           if np.array_equal(frames[-1][j], frames[-1-lag][j])), "")
            start = length = ""
            if early * 20 < W*H*16 and not period:
                seen = {}
                for tick, a in enumerate(frames):
                    key = a[j].tobytes()
                    if key in seen:
                        start = seen[key]
                        length = tick - start
                        break
                    seen[key] = tick
            actual = dict(period_up_to_16_at_256=period,
                          panel="pilot" if int(row["seed"]) <= 32 else "followup",
                          rule=rule, seed=int(row["seed"]), changes_49_64=early,
                          changes_241_256=late, early_below_5pct=early*20 < W*H*16,
                          late_at_least_5pct=late*20 >= W*H*16, final_active=int(frames[-1][j].sum()),
                          sha256_t64=sha256(frames[64][j].tobytes()).hexdigest(),
                          sha256_t256=sha256(frames[256][j].tobytes()).hexdigest(),
                          extra_check_start=start, extra_check_period=length)
            for field in row.keys() | actual.keys():
                if row.get(field) != str(actual.get(field)):
                    errors.append((rule, row["seed"], field, row.get(field), actual.get(field)))
    return errors



if __name__ == "__main__":
    errors = verify()
    if errors:
        for error in errors:
            print(error)
        raise SystemExit(1)
    print("PASS: 640 trajectories, 68 rules, all fields including 1280 frame hashes.")
