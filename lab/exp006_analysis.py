"""Public table and verdicts for EXP-006. Frozen together with the design, before any result.

python -m lab.exp006_analysis FOLDER    writes 006-results.csv and 006-ledger.json
python -m lab.exp006_analysis           writes 006-analysis.json from the public table
python -m lab.exp006_analysis power     prints the expected power from calibration rules
Existing files are never replaced.
"""
from collections import Counter, defaultdict
import csv
import io
import json
from random import Random
import sys

from . import batch
from .exp004_analysis import compare, contrast, direction, kind, save
from .tables import finished, refuse, whole
from .exp006 import (CALIBRATION_START, CONTROL_STEPS, DEGREE, DOCS, END, EXPERIMENT, NODES, RULES,
                     TOPOLOGIES, cases, world)

ALPHA = 0.01  # Two-sided sign test, as applied by exp004_analysis.direction.
CONTRASTS = dict(degrees=("rewired", "random"), grid=("rewired", "lattice"))
OPEN = dict(both=("lattice", "random"))  # No prediction, so no verdict.
CONTROLS = ("one_edge_less", "other_network", "birth_at_2", "other_start")
CONTROL_VALUES = {"same", *map(str, range(CONTROL_STEPS + 1))}
WINDOWS = (128, 256, 512, END)
PANEL_COLUMNS = ("key", "rule", "level", "seed", "topology_seed")
COLUMNS = (*PANEL_COLUMNS, "world", "status", "observe_attempts", "verify_attempts",
           "observe_cpu_s", "verify_cpu_s", "elapsed_s", "peak_bytes", "actual_steps",
           "initial_on", "final_on", "repeated", "first_repeat", "entry", "period",
           "stream_sha256", "frames", "components", "largest_degree", *CONTROLS)
EVIDENCE = ("world", *COLUMNS[COLUMNS.index("actual_steps"):])


def text(value):
    return "" if value is None else str(value)


def export(db, experiment, output):
    rows, design = experiment.cases(), batch.design_digest(experiment)
    records = batch.verified(db, experiment, rows)
    writer = csv.DictWriter(output, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        line = {k: row[k] for k in PANEL_COLUMNS}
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
            line.update({k: report[k] for k in ("frames", "components", "largest_degree")})
            for name, tick in (report["controls"] or {}).items():
                line[name] = "same" if tick is None else tick
        writer.writerow(line)


def read(panel, table):
    """Map key to its result. Missing or unverified cases become None, never a negative."""
    known, out = {row["key"]: row for row in panel}, {}
    for line in table:
        key = line["key"]
        if (key not in known or key in out
                or any(line[k] != text(known[key][k]) for k in PANEL_COLUMNS)):
            raise ValueError(f"Unknown or duplicate case: {key}")
        if not finished(line, EVIDENCE):
            out[key] = None
            continue
        row = known[key]
        whole(line, "initial_on", 0, NODES)
        final = whole(line, "final_on", 0, NODES)
        # Every node of the torus is reachable, so only the other two can fall apart.
        parts = whole(line, "components", 1, 1 if row["level"] == "lattice" else NODES)
        degree = whole(line, "largest_degree", DEGREE, NODES - 1)
        if (line["world"] != world(row).world_id
                or [line["actual_steps"], line["frames"]] != [str(END), str(END + 1)]
                or row["level"] != "random" and degree != DEGREE
                or any(line[name] not in (CONTROL_VALUES if row["detailed"] else ("",))
                       for name in CONTROLS)):
            raise ValueError(f"Incomplete verification: {key}")
        first, entry, period = (whole(line, k, 0, END) if line[k] else None
                                for k in ("first_repeat", "entry", "period"))
        found = (first, entry, period)
        if line["repeated"] == "0":
            valid = found == (None, None, None)
        else:
            valid = (line["repeated"] == "1" and None not in found
                     and 0 <= entry < first <= END and period == first - entry)
        if not valid:
            raise ValueError(f"Invalid cycle: {key}")
        if final == 0 and period not in (None, 1):
            refuse(line, "final_on", "an empty world stays empty, so its period is 1")
        out[key] = dict(first=first, period=period, final_on=final, parts=parts,
                        controls={name: line[name] for name in CONTROLS if line[name]})
    return {key: out.get(key) for key in known}


def compared(panel, results, pair, window=END):
    """The EXP-004 comparison without its equivalence test, which is not registered here."""
    found = contrast(panel, results, pair, window)
    return {k: v for k, v in found.items() if k not in ("margin_p", "approximate_interval")}


def turnover(panel, results, pair):
    """How the end states of the two arrangements differ, by rule group.

    Totals over all rules can cancel, so gains and losses are listed for the rules that moved up,
    moved down or stayed level separately.
    """
    counts = defaultdict(lambda: {level: Counter() for level in pair})
    for row in panel:
        if row["level"] in pair:
            counts[row["rule"]][row["level"]][kind(results[row["key"]])] += 1
    out = {name: Counter() for name in ("more", "fewer", "equal")}
    for by_level in counts.values():
        left, right = (by_level[level] for level in pair)
        if left["missing"] or right["missing"]:
            return None
        change = right["not_detected"] - left["not_detected"]
        group = out["more" if change > 0 else "fewer" if change < 0 else "equal"]
        group["rules"] += 1
        for name in left.keys() | right.keys():
            group[name] += left[name] - right[name]
    return {name: dict(sorted(group.items())) for name, group in out.items()}


def analyze(panel, table):
    results = read(panel, table)
    pairs = CONTRASTS | OPEN
    found = {name: compared(panel, results, pair) for name, pair in pairs.items()}
    levels = {level: [results[r["key"]] for r in panel if r["level"] == level]
              for level in TOPOLOGIES}
    checked = [r for r in results.values() if r and r["controls"]]
    return dict(
        experiment="EXP-006", end=END, alpha=ALPHA,
        missing=sum(r is None for r in results.values()),
        primary=dict(verdict=direction(found["degrees"]), **found["degrees"]),
        secondary=dict(verdict=direction(found["grid"]), **found["grid"]),
        controls=dict(cases=len(checked), told_apart={
            name: sum(r["controls"][name] != "same" for r in checked) for name in CONTROLS}),
        descriptive=dict(
            note="Registered as description. Cannot change a verdict.",
            lattice_random=found["both"],
            detected={k: sum(r is not None and r["first"] is not None for r in v)
                      for k, v in levels.items()},
            end_state={k: dict(sorted(Counter(map(kind, v)).items())) for k, v in levels.items()},
            end_state_change={name: turnover(panel, results, pair) for name, pair in pairs.items()},
            disconnected={k: sum(r is not None and r["parts"] > 1 for r in v)
                          for k, v in levels.items()},
            windows={w: {name: compared(panel, results, pair, w).get("mean")
                         for name, pair in pairs.items()} for w in WINDOWS}))


def power(rules=RULES, trials=3000):
    """Share of resampled calibration sets that support each prediction. Optimistic by design:
    it assumes that unseen rules behave like the calibration rules."""
    rows = json.loads((DOCS / "006-calibration.json").read_text(encoding="ascii"))["cases"]
    share = defaultdict(Counter)
    for row in rows:
        share[row["rule"]][row["level"]] += (row["cycle"] is not None) / 4
    rng, out = Random(CALIBRATION_START), Counter()
    for _ in range(trials):
        drawn = rng.choices(list(share.values()), k=rules)
        for name, (a, b) in CONTRASTS.items():
            out[name] += direction(compare([row[a] - row[b] for row in drawn])) == "supported"
    return {name: out[name] / trials for name in CONTRASTS}


if __name__ == "__main__":
    if sys.argv[1:] == ["power"]:
        print(json.dumps(power()))
    elif len(sys.argv) == 2:
        batch.preflight(EXPERIMENT)
        with batch.connect(sys.argv[1]) as ledger:
            rows = io.StringIO()
            export(ledger, EXPERIMENT, rows)
            totals = json.dumps(batch.summary(ledger), indent=1) + "\n"
        save("006-results.csv", rows.getvalue())
        save("006-ledger.json", totals)
    elif len(sys.argv) == 1:
        with (DOCS / "006-results.csv").open(encoding="utf-8", newline="") as file:
            found = analyze(cases(), csv.DictReader(file))
        save("006-analysis.json", json.dumps(found, indent=1) + "\n")
    else:
        raise SystemExit(__doc__)
