"""Recompute preregistered EXP-002 paired-window metrics."""
import csv
import json
from pathlib import Path


def index(rows):
    result = {}
    for row in rows:
        key = row["case"]
        if key in result:
            raise ValueError("Duplicate case: " + key)
        result[key] = row
    return result


def summarize(labels):
    n = labels.count("late")
    d = n + labels.count("no_repeat")
    u = labels.count("long_missing")
    return dict(total=len(labels), N=n, D=d, U=u,
                ratio=n/d if d else None,
                lower=n/(d+u) if d+u else None,
                upper=(n+u)/(d+u) if d+u else None,
                early=labels.count("early"),
                short_missing=labels.count("short_missing"),
                no_repeat=labels.count("no_repeat"))


def analyze(panel, observations, checks):
    p, o, v = map(index, (panel, observations, checks))
    if (o.keys() | v.keys()) - p.keys():
        raise ValueError("Unknown case")
    labels, rules, seeds = [], {}, {}
    for key, case in p.items():
        row, check = o.get(key, {}), v.get(key, {})
        short, long = row.get("repeated_short"), row.get("repeated_long")
        if short not in ("True", "False"):
            label = "short_missing"
        elif row.get("status") != "done" or check.get("status") != "done":
            label = "long_missing" if short == "False" else "short_missing"
        else:
            if long not in ("True", "False") or (short == "True" and long != "True"):
                raise ValueError("Invalid paired classification: " + key)
            first = int(row["first_repeat"]) if row.get("first_repeat") else None
            if (short == "True") != (first is not None and 0 < first <= 256) or (long == "True") != (first is not None and 0 < first <= 4096):
                raise ValueError("Invalid repeat time: " + key)
            if check.get("frames") != "4097":
                raise ValueError("Incomplete verification: " + key)
            label = "early" if short == "True" else "late" if long == "True" else "no_repeat"
        labels.append(label)
        rules.setdefault(case["rule"], []).append(label)
        seeds.setdefault(str(case["seed"]), []).append(label)
    return dict(overall=summarize(labels),
                by_rule={k:summarize(v) for k,v in rules.items()},
                by_seed={k:summarize(v) for k,v in seeds.items()})


def main():
    root = Path(__file__).resolve().parents[1] / "docs" / "experiments"
    panel = json.loads((root / "002-panel.json").read_text(encoding="utf-8"))["cases"]
    def read(name):
        with (root / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    print(json.dumps(analyze(panel, read("002-observe.csv"), read("002-verify.csv")), indent=2))


if __name__ == "__main__":
    main()
