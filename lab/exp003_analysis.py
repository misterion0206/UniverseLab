"""Recompute EXP-003 from the public table. Written before any formal result was read.

`primary` and `secondary` use the frozen exp003.contrast. Everything under
`exploratory` is outside the frozen design and cannot change the verdict.
"""
from collections import Counter
import csv
import json
from pathlib import Path

from .exp003 import CUTOFFS, END, contrast

WINDOWS = (64, 256, 512, END)


def read(pairs, table):
    """Map (pair, level) to its row. Unverified or incomplete cases become None."""
    known = {(p["pair"], level): p for p in pairs for level in CUTOFFS}
    rows = {}
    for row in table:
        key = row["pair"], row["level"]
        if key not in known or key in rows:
            raise ValueError(f"Unknown or duplicate case: {key}")
        if row["status"] != "done":
            rows[key] = None
            continue
        cells = 64 if known[key]["scalar_check"] else 0
        if (row["actual_steps"], row["frames"], row["cells"]) != (str(END), str(END + 1), str(cells)):
            raise ValueError(f"Incomplete verification: {key}")
        cycle = [int(row[k]) if row[k] else None for k in ("first_repeat", "entry", "period")]
        if any(v is None for v in cycle) != all(v is None for v in cycle):
            raise ValueError(f"Partial cycle: {key}")
        if cycle[0] is not None and not (0 <= cycle[1] < cycle[0] <= END
                                         and cycle[2] == cycle[0] - cycle[1]):
            raise ValueError(f"Invalid cycle: {key}")
        rows[key] = dict(first=cycle[0], period=cycle[2], final_on=int(row["final_on"]))
    return {key: rows.get(key) for key in known}


def outcomes(rows, window=END):
    return {key: None if row is None else row["first"] is not None and row["first"] <= window
            for key, row in rows.items()}


def leave_one_out(result):
    """Smallest and largest mean after removing any one rule or any one shared seed."""
    if not result["complete"] or len(result["by_rule"]) < 2:
        return None
    rules, seeds = result["by_rule"], result["by_seed"]
    total = sum(rules.values())
    by_rule = [(total - d) / (len(rules) - 1) for d in rules.values()]
    by_seed = [(total - d) / len(rules) for d in seeds.values()]
    return dict(rule=[min(by_rule), max(by_rule)], seed=[min(by_seed), max(by_seed)])


def kind(row):
    if row is None:
        return "missing"
    if row["first"] is None:
        return "not_detected"
    if row["period"] == 1:
        return "fixed_empty" if row["final_on"] == 0 else "fixed_nonempty"
    return "period_2" if row["period"] == 2 else "period_3_or_more"


def analyze(pairs, table):
    rows = read(pairs, table)
    full = outcomes(rows)
    result = dict(experiment="EXP-003", end=END,
                  missing=sum(row is None for row in rows.values()),
                  detected={level: sum(full[p["pair"], level] is True for p in pairs)
                            for level in CUTOFFS},
                  primary=contrast(pairs, full, "low"), secondary=contrast(pairs, full, "high"))
    explore = result["exploratory"] = dict(
        note="Not preregistered. Describes this panel and cannot change the verdict.",
        leave_one_out={k: leave_one_out(result[k]) for k in ("primary", "secondary")},
        discordance={}, windows={}, end_state={})
    for level in ("low", "high"):
        both = Counter((full[p["pair"], level], full[p["pair"], "base"]) for p in pairs)
        explore["discordance"][level] = dict(
            both=both[True, True], only_level=both[True, False],
            only_base=both[False, True], neither=both[False, False])
    for window in WINDOWS:
        seen = outcomes(rows, window)
        explore["windows"][window] = dict(
            detected={level: sum(seen[p["pair"], level] is True for p in pairs) for level in CUTOFFS},
            mean={level: contrast(pairs, seen, level)["mean"] for level in ("low", "high")})
    for level in CUTOFFS:
        explore["end_state"][level] = dict(sorted(Counter(
            kind(rows[p["pair"], level]) for p in pairs).items()))
    return result


def main():
    root = Path(__file__).resolve().parents[1] / "docs/experiments"
    pairs = json.loads((root / "003-panel.json").read_text(encoding="utf-8"))["pairs"]
    with (root / "003-results.csv").open(encoding="utf-8", newline="") as file:
        print(json.dumps(analyze(pairs, csv.DictReader(file)), indent=2))


if __name__ == "__main__":
    main()
