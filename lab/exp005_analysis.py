"""Public table and verdicts for EXP-005. Frozen together with the design, before any result.

python -m lab.exp005_analysis FOLDER    writes 005-results.csv and 005-ledger.json
python -m lab.exp005_analysis           writes 005-analysis.json from the public table
python -m lab.exp005_analysis power     prints the expected power from calibration settings
Existing files are never replaced.
"""
from collections import defaultdict
import csv
import io
import json
from random import Random
import sys

from . import batch
from .tables import finished, number, refuse, whole
from .exp004_analysis import save, sign_p
from .exp005 import (CALIBRATION_START, DOCS, END, EXPERIMENT, GRAINS, SEEDS, SETS, SHAPE, SNAPSHOTS,
                     STRUCTURE, SUBSTEPS, TOLERANCE, cases, ref, spread, world)

ALPHA = 0.01
PANEL_COLUMNS = ("key", "set", "feed", "kill", "level", "seed")
RUNS = ("step", "half")  # The chosen time step and the halved one.
CONTROLS = ("open_boundary", "kill_plus", "other_start")
SPREADS = [f"{run}_spread_{tick}" for run in RUNS for tick in SNAPSHOTS]
COLUMNS = (*PANEL_COLUMNS, "step_world", "half_world", "status", "observe_attempts",
           "verify_attempts", "observe_cpu_s", "verify_cpu_s", "elapsed_s", "peak_bytes",
           "actual_steps", *SPREADS, "halving_gap", "split_tick", "reference_gap",
           "reference_spread", *CONTROLS, "stream_sha256")
EVIDENCE = (*COLUMNS[COLUMNS.index("actual_steps"):], "step_world", "half_world")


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
                         ("actual_steps", "halving_gap", "split_tick", "stream_sha256")})
            line.update(zip(("step_world", "half_world"), record["worlds"]))
            line.update(zip(SPREADS, (v for run in record["spread"] for v in run)))
            report = json.loads(db.execute("SELECT report FROM checks WHERE key=?",
                                           (row["key"],)).fetchone()[0])
            line.update(reference_gap=max(report["reference_gaps"]),
                        reference_spread=report["reference_spread"], **(report["controls"] or {}))
        writer.writerow(line)


ROUNDING = 1e-12


def start_spread(row):
    """Spread of the registered start, rebuilt by the independent reference."""
    return spread(ref.initial(row["seed"], SHAPE, GRAINS[row["level"]]))


def read(panel, table):
    """Map key to its result. Missing or unverified cases become None, never a negative."""
    known, out = {row["key"]: row for row in panel}, {}
    for line in table:
        key = line["key"]
        if (key not in known or key in out
                or any(line[k] != str(known[key][k]) for k in PANEL_COLUMNS)):
            raise ValueError(f"Unknown or duplicate case: {key}")
        if not finished(line, EVIDENCE):
            out[key] = None
            continue
        # Concentrations start in 0 to 1, so a spread above 1 is no measurement.
        found = {run: {t: number(line, f"{run}_spread_{t}", 1) for t in SNAPSHOTS} for run in RUNS}
        gap, reference = number(line, "halving_gap"), number(line, "reference_gap")
        other = number(line, "reference_spread", 1)
        if line["split_tick"]:
            whole(line, "split_tick", 1, END)
        for run in RUNS:
            if abs(found[run][0] - start_spread(known[key])) > ROUNDING:
                refuse(line, f"{run}_spread_0", "not the start of this case")
        # Two fields that differ by at most d in every cell have spreads that differ by at most d.
        for tick in SNAPSHOTS:
            if abs(found["step"][tick] - found["half"][tick]) > gap + ROUNDING:
                refuse(line, f"half_spread_{tick}", "further apart than halving_gap allows")
        if abs(found["half"][END] - other) > reference + ROUNDING:
            refuse(line, "reference_spread", "further apart than reference_gap allows")
        if (line["actual_steps"] != str(END) or (line["split_tick"] == "") != (gap <= TOLERANCE)
                or [line["step_world"], line["half_world"]]
                != [world(known[key], n).world_id for n in SUBSTEPS]
                or line["split_tick"] == "" and reference > TOLERANCE
                or any((line[c] != "") != known[key]["detailed"] for c in CONTROLS)):
            raise ValueError(f"Incomplete verification: {key}")
        out[key] = dict(found, gap=gap, reference=reference, reference_spread=other,
                        controls={c: number(line, c) for c in CONTROLS if line[c]})
    return {key: out.get(key) for key in known}


def compare(panel, results, run, bar=STRUCTURE, tick=END):
    """Setting by setting: share of coarse starts with structure minus share of fine starts."""
    shares = defaultdict(lambda: dict.fromkeys(GRAINS, 0))
    for row in panel:
        result = results[row["key"]]
        if result is None:
            return dict(complete=False, verdict="not_computed")
        shares[row["set"]][row["level"]] += (result[run][tick] > bar) / SEEDS
    values = [s["coarse"] - s["fine"] for s in shares.values()]
    up, down, mean = sum(v > 0 for v in values), sum(v < 0 for v in values), sum(values) / len(values)
    p = sign_p(up, down)
    # Undecided also when most settings and the average point opposite ways.
    clear = p <= ALPHA and (up - down) * mean > 0
    verdict = "undecided" if not clear else "supported" if up > down else "contradicted"
    return dict(complete=True, verdict=verdict, settings=len(values), positive=up, negative=down,
                zero=len(values) - up - down, mean=mean, sign_p=p)


def combine(step, half):
    """One verdict from both step sizes. Only opposite directions are blamed on the method.

    When just one of them passes, a single setting near the threshold can be the reason, so the
    answer is undecided and the disagreement is reported next to it.
    """
    if step == half:
        return step
    return "depends_on_time_step" if {step, half} == {"supported", "contradicted"} else "undecided"


def analyze(panel, table):
    results = read(panel, table)
    found = {run: compare(panel, results, run) for run in RUNS}
    done = [r for r in results.values() if r]
    checked = [r for r in done if r["controls"]]
    shares = {level: {run: sum(results[r["key"]][run][END] > STRUCTURE for r in panel
                               if r["level"] == level and results[r["key"]]) for run in RUNS}
              for level in GRAINS}
    return dict(
        experiment="EXP-005", end=END, alpha=ALPHA, structure=STRUCTURE, tolerance=TOLERANCE,
        missing=sum(r is None for r in results.values()),
        verdict=combine(*(found[run]["verdict"] for run in RUNS)),
        steps_agree=found["step"]["verdict"] == found["half"]["verdict"],
        primary=found["step"], halved=found["half"],
        numerics=dict(
            largest_halving_gap=max((r["gap"] for r in done), default=None),
            beyond_tolerance=sum(r["gap"] > TOLERANCE for r in done),
            largest_reference_gap=max((r["reference"] for r in done), default=None),
            class_changed_by_halving=sum((r["step"][END] > STRUCTURE) != (r["half"][END] > STRUCTURE)
                                         for r in done),
            class_changed_by_reference=sum((r["half"][END] > STRUCTURE)
                                           != (r["reference_spread"] > STRUCTURE) for r in done)),
        controls=dict(cases=len(checked), told_apart={
            c: sum(r["controls"][c] > TOLERANCE for r in checked) for c in CONTROLS}),
        descriptive=dict(
            note="Registered as description. Cannot change a verdict.", structured=shares,
            other_bars={bar: compare(panel, results, "step", bar) for bar in (0.001, 0.05)},
            tick_256=compare(panel, results, "step", tick=256)))


def power(sets=SETS, trials=3000):
    """Share of resampled calibration sets that support the prediction. Optimistic by design:
    it assumes that unseen settings behave like the calibration settings."""
    rows = json.loads((DOCS / "005-calibration.json").read_text(encoding="ascii"))["cases"]
    shares = defaultdict(float)
    for row in rows:
        shares[row["set"]] += (row["spread"][0][-1] > STRUCTURE) * (1 if row["level"] == "coarse" else -1)
    rng, hits, values = Random(CALIBRATION_START), 0, list(shares.values())
    for _ in range(trials):
        drawn = rng.choices(values, k=sets)
        up, down = sum(v > 0 for v in drawn), sum(v < 0 for v in drawn)
        hits += sign_p(up, down) <= ALPHA and up > down and sum(drawn) > 0
    return hits / trials


if __name__ == "__main__":
    if sys.argv[1:] == ["power"]:
        print(power())
    elif len(sys.argv) == 2:
        batch.preflight(EXPERIMENT)
        with batch.connect(sys.argv[1]) as ledger:
            rows = io.StringIO()
            export(ledger, EXPERIMENT, rows)
            totals = json.dumps(batch.summary(ledger), indent=1) + "\n"
        save("005-results.csv", rows.getvalue())
        save("005-ledger.json", totals)
    elif len(sys.argv) == 1:
        with (DOCS / "005-results.csv").open(encoding="utf-8", newline="") as file:
            found = analyze(cases(), csv.DictReader(file))
        save("005-analysis.json", json.dumps(found, indent=1) + "\n")
    else:
        raise SystemExit(__doc__)
