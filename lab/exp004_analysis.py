"""Public table and verdicts for EXP-004. Frozen together with the design, before any result.

python -m lab.exp004_analysis FOLDER    writes 004-results.csv and 004-ledger.json
python -m lab.exp004_analysis           writes 004-analysis.json from the public table
python -m lab.exp004_analysis power     prints the expected power from calibration rules
Existing files are never replaced.
"""
from collections import Counter
import csv
import io
import json
from math import comb, exp, log, sqrt
from random import Random
import sys

from . import batch
from .exp004 import (CALIBRATION_START, CONTROL_STEPS, DOCS, END, EXPERIMENT, RULES,
                     SCALAR_STEPS, SHAPES, cases)

ALPHA = 0.01                                 # Two-sided sign test.
MARGIN, MARGIN_ALPHA, STAKE = 0.05, 0.025, 0.7  # Equivalence. Each side has its own level.
CONTRASTS = dict(size=("small", "base"), count=("small", "flat"), form=("flat", "base"))
CONTROLS = ("open_boundary", "birth_at_4", "birth_edge", "other_start")
CONTROL_VALUES = {"same", *map(str, range(CONTROL_STEPS + 1))}
WINDOWS = (128, 256, 512, END)
COLUMNS = ("key", "rule", "level", "seed", "world", "status", "observe_attempts",
           "verify_attempts", "observe_cpu_s", "verify_cpu_s", "elapsed_s", "peak_bytes",
           "actual_steps", "initial_on", "final_on", "repeated", "first_repeat", "entry", "period",
           "stream_sha256", "frames", "scalar_steps", *CONTROLS)


def export(db, experiment, output):
    rows, design = experiment.cases(), batch.design_digest(experiment)
    records = batch.verified(db, experiment, rows)
    writer = csv.DictWriter(output, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        line = {k: row[k] for k in ("key", "rule", "level", "seed")}
        line.update(batch.costs(db, row["key"], design))
        record = records[row["key"]]
        if (record is None) != (line["status"] != "done"):
            raise ValueError(f"Unreconciled ledger: {row['key']}")
        if record is not None:
            line.update({k: record[k] for k in
                         ("world", "actual_steps", "initial_on", "final_on", "stream_sha256")})
            line.update(record["cycle"] or {}, repeated=int(record["repeated"]))
            report = json.loads(db.execute("SELECT report FROM checks WHERE key=?",
                                           (row["key"],)).fetchone()[0])
            line.update(frames=report["frames"], scalar_steps=report["scalar_steps"])
            for name, tick in (report["controls"] or {}).items():
                line[name] = "same" if tick is None else tick
        writer.writerow(line)


def read(panel, table):
    """Map key to its result. Missing or unverified cases become None, never a negative."""
    known, out = {row["key"]: row for row in panel}, {}
    for line in table:
        key = line["key"]
        if (key not in known or key in out
                or any(line[k] != str(known[key][k]) for k in ("rule", "level", "seed"))):
            raise ValueError(f"Unknown or duplicate case: {key}")
        if line["status"] != "done":
            out[key] = None
            continue
        steps = SCALAR_STEPS if known[key]["detailed"] else 0
        if ([line[k] for k in ("actual_steps", "frames", "scalar_steps")]
                != [str(END), str(END + 1), str(steps)]
                or any(line[name] not in (CONTROL_VALUES if known[key]["detailed"] else ("",))
                       for name in CONTROLS)):
            raise ValueError(f"Incomplete verification: {key}")
        first, entry, period = (int(line[k]) if line[k] else None
                                for k in ("first_repeat", "entry", "period"))
        found = (first, entry, period)
        if line["repeated"] == "0":
            valid = found == (None, None, None)
        else:
            valid = (line["repeated"] == "1" and None not in found
                     and 0 <= entry < first <= END and period == first - entry)
        if not valid:
            raise ValueError(f"Invalid cycle: {key}")
        out[key] = dict(first=first, period=period, final_on=int(line["final_on"]),
                        controls={name: line[name] for name in CONTROLS if line[name]})
    return {key: out.get(key) for key in known}


def sign_p(positive, negative):
    """Exact two-sided sign test. Under no size effect either direction is equally likely."""
    n = positive + negative
    tail = sum(comb(n, k) for k in range(max(positive, negative), n + 1))
    return min(1.0, 2 * tail / 2**n)


def below(values, bound):
    """p-value against "the population mean is at least bound". Values lie in [-1, 1].

    Under that claim each factor is nonnegative with mean at most 1, so by Markov the product
    reaches 1/p with probability at most p. This holds for any distribution, any number of
    ties, and for rules drawn without replacement. STAKE was fixed before any formal world.
    """
    return min(1.0, exp(-sum(log(1 - STAKE * (v - bound)) for v in values)))


def compare(values):
    """Statistics of one difference per rule."""
    mean = sum(values) / len(values)
    half = 1.96 * sqrt(sum((v - mean)**2 for v in values) / (len(values) - 1) / len(values))
    positive, negative = sum(v > 0 for v in values), sum(v < 0 for v in values)
    return dict(complete=True, rules=len(values), positive=positive, negative=negative,
                zero=len(values) - positive - negative, mean=mean,
                approximate_interval=[mean - half, mean + half],  # Description only.
                sign_p=sign_p(positive, negative), margin_p=dict(
                    below_upper=below(values, MARGIN),
                    above_lower=below([-v for v in values], MARGIN),
                    above_upper=below([-v for v in values], -MARGIN),
                    below_lower=below(values, -MARGIN)))


def contrast(panel, results, pair, window=END):
    """Rule by rule: share of seeds with a repeat at the first size minus the second."""
    hits, totals = Counter(), Counter()
    for row in panel:
        if row["level"] not in pair:
            continue
        result = results[row["key"]]
        if result is None:
            return dict(pair=pair, complete=False)
        totals[row["rule"], row["level"]] += 1
        hits[row["rule"], row["level"]] += result["first"] is not None and result["first"] <= window
    rules = list(dict.fromkeys(row["rule"] for row in panel))
    values = [hits[r, pair[0]] / totals[r, pair[0]] - hits[r, pair[1]] / totals[r, pair[1]]
              for r in rules]
    return dict(pair=pair, **compare(values))


def direction(result):
    if not result["complete"]:
        return "not_computed"
    more = result["positive"] - result["negative"]
    if result["sign_p"] > ALPHA or more * result["mean"] <= 0:
        return "undecided"  # Also when most rules and the average point opposite ways.
    return "supported" if more > 0 else "contradicted"


def equivalent(result):
    """Supported only when a mean at or beyond either margin is rejected."""
    if not result["complete"]:
        return "not_computed"
    p = {name: value <= MARGIN_ALPHA for name, value in result["margin_p"].items()}
    if p["below_upper"] and p["above_lower"]:
        return "supported"
    return "contradicted" if p["above_upper"] or p["below_lower"] else "undecided"


def kind(result):
    if result is None:
        return "missing"
    if result["first"] is None:
        return "not_detected"
    if result["period"] == 1:
        return "fixed_nonempty" if result["final_on"] else "fixed_empty"
    return "period_2" if result["period"] == 2 else "period_3_or_more"


def analyze(panel, table):
    results = read(panel, table)
    found = {name: contrast(panel, results, pair) for name, pair in CONTRASTS.items()}
    levels = {level: [results[r["key"]] for r in panel if r["level"] == level] for level in SHAPES}
    checked = [r for r in results.values() if r and r["controls"]]
    return dict(
        experiment="EXP-004", end=END, alpha=ALPHA, margin=MARGIN,
        margin_alpha=MARGIN_ALPHA, stake=STAKE,
        missing=sum(r is None for r in results.values()),
        primary=dict(verdict=direction(found["size"]), **found["size"]),
        secondary=dict(count=dict(verdict=direction(found["count"]), **found["count"]),
                       form=dict(verdict=equivalent(found["form"]), **found["form"])),
        controls=dict(cases=len(checked), told_apart={
            name: sum(r["controls"][name] != "same" for r in checked) for name in CONTROLS}),
        descriptive=dict(
            note="Registered as description. Cannot change a verdict.",
            detected={k: sum(r is not None and r["first"] is not None for r in v)
                      for k, v in levels.items()},
            end_state={k: dict(sorted(Counter(map(kind, v)).items())) for k, v in levels.items()},
            windows={w: {name: contrast(panel, results, pair, w).get("mean")
                         for name, pair in CONTRASTS.items()} for w in WINDOWS}))


def power(rules=RULES, trials=3000):
    """Share of resampled calibration sets that support each prediction. Optimistic by design:
    it assumes that unseen rules behave like the calibration rules."""
    rows = json.loads((DOCS / "004-calibration.json").read_text(encoding="ascii"))["calibration"]
    share = [{k: sum(x is not None for x in v) / len(v) for k, v in row["first_repeat"].items()}
             for row in rows]
    rng, out = Random(CALIBRATION_START), Counter()
    for _ in range(trials):
        drawn = rng.choices(share, k=rules)
        for name, (a, b) in CONTRASTS.items():
            verdict = equivalent if name == "form" else direction
            out[name] += verdict(compare([row[a] - row[b] for row in drawn])) == "supported"
    return {name: out[name] / trials for name in CONTRASTS}


def save(name, text):
    """Written here, not by a shell redirect, so encoding and line ends never vary."""
    with (DOCS / name).open("x", encoding="utf-8", newline="\n") as file:
        file.write(text)


if __name__ == "__main__":
    if sys.argv[1:] == ["power"]:
        print(json.dumps(power()))
    elif len(sys.argv) == 2:
        batch.preflight(EXPERIMENT)
        with batch.connect(sys.argv[1]) as ledger:
            rows = io.StringIO()
            export(ledger, EXPERIMENT, rows)
            totals = json.dumps(batch.summary(ledger), indent=1) + "\n"
        save("004-results.csv", rows.getvalue())
        save("004-ledger.json", totals)
    elif len(sys.argv) == 1:
        with (DOCS / "004-results.csv").open(encoding="utf-8", newline="") as file:
            found = analyze(cases(), csv.DictReader(file))
        save("004-analysis.json", json.dumps(found, indent=1) + "\n")
    else:
        raise SystemExit(__doc__)
