"""Check the public evidence of an experiment before anything is concluded from it.

python tools/data_check.py [EXP-002 EXP-003 ...]          every public check, all by default
python tools/data_check.py EXP-004 --ledger FOLDER       also compare with the local ledger, read-only
python tools/data_check.py EXP-004 --replay RULES        also simulate that many rules again

Written after EXP-004, whose frozen analysis accepts impossible cell counts, world ids and
digests. The frozen programs stay as they were. This tool shares no code with them: identities,
start counts and totals are rebuilt here. Every problem is listed with its case and column.
Without --replay a believable but false step number is caught only by the fingerprint.
"""
from collections import Counter, defaultdict
from contextlib import closing
import csv
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tomllib

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference import exp003_recheck as again3, exp004_recheck as again4, exp005_recheck as again5, exp006_recheck as again6

ROOT = Path(__file__).resolve().parents[1]
DOCS = "docs/experiments"
HEX = re.compile(r"[0-9a-f]{64}")
WHOLE = re.compile(r"0|[1-9][0-9]*")
DECIMAL = re.compile(r"(0|[1-9][0-9]*)(\.[0-9]+)?(e-[0-9]+)?")
LEVELS3 = {"low": 268435456, "base": 1202590843, "high": 2147483648}
SHAPES4 = {"small": (8, 8, 8), "flat": (8, 16, 32), "base": (16, 16, 16)}
CUTOFF4, GRID = 600_000_000, (72, 128)
CONTROLS4 = ("open_boundary", "birth_at_4", "birth_edge", "other_start")
COSTS = ("observe_attempts", "verify_attempts", "observe_cpu_s", "verify_cpu_s", "elapsed_s",
         "peak_bytes")
COLUMNS = {
    "002-observe.csv": ("case", "status", "attempts", "cpu_s", "elapsed_s", "peak_bytes",
                        "actual_steps", "inferred_steps", "verification_steps", "first_repeat", "entry",
                        "period", "repeated_short", "repeated_long", "stream_sha256"),
    "002-verify.csv": ("case", "status", "attempts", "cpu_s", "elapsed_s", "peak_bytes", "frames",
                       "scalar_transitions", "wrong_boundary_cells"),
    "003-results.csv": ("pair", "level", "world", "status", *COSTS, "actual_steps", "initial_on",
                        "final_on", "first_repeat", "entry", "period", "stream_sha256", "frames", "cells"),
    "004-results.csv": ("key", "rule", "level", "seed", "world", "status", *COSTS, "actual_steps",
                        "initial_on", "final_on", "repeated", "first_repeat", "entry", "period",
                        "stream_sha256", "frames", "scalar_steps", *CONTROLS4),
    "005-results.csv": ("key", "set", "feed", "kill", "level", "seed", "step_world", "half_world", "status",
                        *COSTS, *again5.MEASURED, "stream_sha256"),
    "006-results.csv": ("key", *again6.IDENTITY, "world", "status", *COSTS, *again6.MEASURED)}


# ---- identities and starts, rebuilt without the engine ----

def identity(family, rule, seed, cutoff, shape):
    """SHA-256 of the canonical world document, as described in docs/ARCHITECTURE.md."""
    flat = family == "2d"
    document = dict(
        schema=2 if flat and cutoff != LEVELS3["base"] else 1, engine="1" if flat else "volume-1",
        family=f"binary-outer-totalistic-{family}", family_version=1, rule=rule, seed=seed,
        dtype="uint8", encoding="row-major-uint8", boundary="periodic", update="synchronous",
        neighborhood="Moore radius 1, center excluded", step_ticks=1,
        initialization=dict(generator="xorshift32", shift_order=["left 13", "right 17", "left 5"],
                            order="row-major, advance before comparison", on_if_below=cutoff))
    document["shape_yx" if flat else "shape_zyx"] = shape
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=16)
def start_counts(seeds, cutoffs, cells):
    """Open cells at step 0 for every (seed, cutoff)."""
    state = np.array(seeds, dtype=np.uint32)
    total = {cutoff: np.zeros(len(seeds), dtype=np.int64) for cutoff in cutoffs}
    for _ in range(cells):
        state ^= state << np.uint32(13)
        state ^= state >> np.uint32(17)
        state ^= state << np.uint32(5)
        for cutoff, count in total.items():
            count += state < cutoff
    return {(seed, cutoff): int(n) for cutoff, count in total.items()
            for seed, n in zip(seeds, count)}


# ---- single values ----

class Row:
    """One table line. Each reader notes a problem and returns None instead of raising."""

    def __init__(self, line, name, problems):
        self.line, self.name, self.problems = line, name, problems

    def bad(self, column, reason):
        self.problems.append(f"{self.name}: {column}: {reason}")

    def whole(self, column, low=0, high=None):
        text = self.line[column]
        if not WHOLE.fullmatch(text):
            return self.bad(column, f"not a whole number: {text!r}")
        value = int(text)
        if value < low or high is not None and value > high:
            return self.bad(column, f"{value} is outside {low} to {'any' if high is None else high}")
        return value

    def cost(self, column):
        text = self.line[column]
        if not DECIMAL.fullmatch(text) or not math.isfinite(float(text)):
            return self.bad(column, f"not a finite cost of zero or more: {text!r}")
        return float(text)

    def same(self, column, expected, reason="does not match the panel"):
        if self.line[column] != str(expected):
            self.bad(column, f"{reason}: {self.line[column]!r}, expected {str(expected)!r}")

    def digest(self, column):
        if not HEX.fullmatch(self.line[column]):
            self.bad(column, f"not a SHA-256: {self.line[column]!r}")

    def cycle(self, end):
        """(first, entry, period), or None when no repeat is recorded. Never half a cycle."""
        names = ("first_repeat", "entry", "period")
        blank = [n for n in names if self.line[n] == ""]
        if len(blank) == 3:
            return None
        for name in blank:
            self.bad(name, "missing while the rest of the cycle is present")
        values = [None if n in blank else self.whole(n, low, end)
                  for n, low in zip(names, (1, 0, 1))]
        if None not in values and values[0] - values[1] != values[2]:
            self.bad("period", f"{values[2]} is not first_repeat {values[0]} minus entry {values[1]}")
        return tuple(values)


def table(text, name, problems):
    """Strict CSV: registered columns, one value each, no reordering."""
    if text.startswith("\ufeff") or "\r" in text or not text.endswith("\n"):
        problems.append(f"{name}: encoding: unexpected mark, line end or cut-off last line")
    lines = list(csv.reader(io.StringIO(text)))
    if not lines or tuple(lines[0]) != COLUMNS[name]:
        problems.append(f"{name}: header: columns differ from the contract")
        return []
    out = []
    for number, values in enumerate(lines[1:], 2):
        if len(values) != len(lines[0]):
            problems.append(f"{name} line {number}: {len(values)} values for {len(lines[0])} columns")
        else:
            out.append(dict(zip(lines[0], values)))
    return out


def roster(rows, keys, label, problems):
    """Every panel case exactly once and in panel order. Returns the lines of known cases."""
    seen, known = Counter(keys(row) for row in rows), dict.fromkeys(label)
    for key, count in seen.items():
        if key not in known:
            problems.append(f"{key}: case: not in the panel")
        elif count > 1:
            problems.append(f"{key}: case: listed {count} times")
    problems += [f"{key}: case: missing from the table" for key in known if key not in seen]
    found = [keys(row) for row in rows if keys(row) in known]
    if set(found) == set(known) and len(found) == len(known) and found != list(known):
        problems.append("table: case: order differs from the panel")
    return {keys(row): row for row in rows if keys(row) in known}


def unfinished(row, columns, allowed=("missing",)):
    """A case without a verified result must not carry one. It is never a negative."""
    if row.line["status"] not in allowed:
        row.bad("status", f"unknown status {row.line['status']!r}")
    for column in columns:
        if row.line[column] != "":
            row.bad(column, "an unfinished case carries a result")


def attempts(row, column, done):
    row.whole(column, 1 if done else 0)


def unique(rows, column, problems):
    for value, count in Counter(r[column] for r in rows if r[column]).items():
        if count > 1:
            problems.append(f"{column}: {value[:16]}… is shared by {count} different worlds")


def ending(row, cells, first, cycle, end):
    """Cell counts must fit the grid, the rebuilt start and the recorded cycle."""
    begin, final = row.whole("initial_on", 0, cells), row.whole("final_on", 0, cells)
    if begin is not None and begin != first:
        row.bad("initial_on", f"{begin}, but this seed starts with {first}")
    if final is None or begin is None or cycle is None or None in cycle:
        return final
    if final == 0 and cycle[2] != 1:
        row.bad("final_on", "an empty world stays empty, so its period must be 1")
    if cycle[1] == 0 and end % cycle[2] == 0 and final != first:
        row.bad("final_on", f"this cycle is back at its start, which has {first} open cells")
    return final


def kind(result):
    if result["cycle"] is None:
        return "not_detected"
    period = result["cycle"][2]
    if period == 1:
        return "fixed_nonempty" if result["final_on"] else "fixed_empty"
    return "period_2" if period == 2 else "period_3_or_more"


# ---- comparison with published summaries ----

def differ(mine, public, at):
    """Both directions: a number missing here or there is a difference too."""
    if isinstance(mine, dict) and isinstance(public, dict):
        return [line for key in mine.keys() | public.keys()
                for line in ([f"{at}.{key}: only in one of the two"] if key not in mine or key not in public
                             else differ(mine[key], public[key], f"{at}.{key}"))]
    if isinstance(mine, (list, tuple)) and isinstance(public, list) and len(mine) == len(public):
        return [line for i, (a, b) in enumerate(zip(mine, public)) for line in differ(a, b, f"{at}[{i}]")]
    number = (int, float)
    if (isinstance(mine, number) and isinstance(public, number)
            and isinstance(mine, bool) == isinstance(public, bool)):
        same = math.isclose(mine, public, rel_tol=1e-9, abs_tol=1e-15)
    else:
        same = type(mine) is type(public) and mine == public
    return [] if same else [f"{at}: published {public!r}, the table gives {mine!r}"]


def places(value, digits, sign=False):
    """Half up, with the minus sign used in the reports."""
    exact = Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    return f"{exact:{'+' if sign else ''}}".replace("-", "−")


def short(p):
    return re.sub(r"e-0*", "e-", f"{p:.1e}") if p < 1e-3 else f"{p:.4f}"


def quoted(report, claims):
    return [f"report: this text should follow from the table but is absent: {claim!r}"
            for claim in claims if claim not in report]


# ---- EXP-002: 256 worlds, two tables, no world ids or cell counts in public ----

def check_002(data):
    problems, end, results = [], 4096, {}
    cases = {c["case"]: c for c in data["002-panel.json"]["cases"]}
    grid_panel(list(cases.values()), "case", 32, 8, problems)
    observed = roster(data["002-observe.csv"], lambda r: r["case"], cases, problems)
    verified = roster(data["002-verify.csv"], lambda r: r["case"], cases, problems)
    states = ("pending", "stopped", "failed")
    for key, case in cases.items():
        if key not in observed or key not in verified:
            continue
        seen, check = Row(observed[key], key, problems), Row(verified[key], f"{key} (verify)", problems)
        finished = [part.line["status"] == "done" for part in (seen, check)]
        for part, done in zip((seen, check), finished):
            attempts(part, "attempts", done)
            for column in ("cpu_s", "elapsed_s"):
                part.cost(column)
            if done:
                part.whole("peak_bytes", 1)
        if not finished[0]:
            unfinished(seen, COLUMNS["002-observe.csv"][6:], states)
        if not finished[1]:
            unfinished(check, COLUMNS["002-verify.csv"][6:], states)
        if not all(finished):
            continue
        seen.same("actual_steps", end, "incomplete window")
        seen.same("inferred_steps", 0, "the design computes every step")
        seen.digest("stream_sha256")
        cycle = seen.cycle(end)
        first = cycle[0] if cycle else None
        seen.same("repeated_short", first is not None and first <= 256, "disagrees with first_repeat")
        seen.same("repeated_long", first is not None, "disagrees with first_repeat")
        seen.same("verification_steps", cycle[1] if cycle else 0, "disagrees with entry")
        check.same("frames", end + 1, "incomplete verification")
        check.same("scalar_transitions", 256 if case["scalar_check"] else 0)
        if case["scalar_check"]:
            check.whole("wrong_boundary_cells", 0, 9216)
        else:
            check.same("wrong_boundary_cells", "", "this case has no control")
        results[key] = first
    unique(data["002-observe.csv"], "stream_sha256", problems)
    if problems:
        return problems, None

    def label(key):
        """A case lacking either phase has no result. EXP-002 is closed and has none of these."""
        if key not in results:
            return "short_missing"
        first = results[key]
        return "no_repeat" if first is None else "early" if first <= 256 else "late"

    def summary(keys):
        count = Counter(map(label, keys))
        n, d = count["late"], count["late"] + count["no_repeat"]
        share = n / d if d else None
        return dict(total=len(keys), N=n, D=d, U=0, ratio=share, lower=share, upper=share,
                    early=count["early"], short_missing=count["short_missing"], no_repeat=count["no_repeat"])

    groups = {}
    for name in ("rule", "seed"):
        groups[name] = defaultdict(list)
        for key, case in cases.items():
            groups[name][str(case[name])].append(key)
    mine = dict(overall=summary(cases), by_rule={k: summary(v) for k, v in groups["rule"].items()},
                by_seed={k: summary(v) for k, v in groups["seed"].items()})
    problems += differ(mine, data["002-analysis.json"], "analysis")
    cpu = [sum(float(r["cpu_s"]) for r in data[f"002-{part}.csv"]) for part in ("observe", "verify")]
    if sum(cpu) > 2400:
        problems.append(f"table: cpu_s: {sum(cpu):.1f} exceeds the registered 2400")
    total = mine["overall"]
    claims = [f"N={total['N']}、D={total['D']}、U={total['U']}，N/D={100 * total['ratio']:.5f}%",
              f"{total['early']} 例短窗已重複，{total['N']} 例晚發，{total['no_repeat']} 例長窗未檢出",
              f"{sum(int(r['actual_steps'] or 0) for r in data['002-observe.csv'])} 實算步",
              f"{sum(int(r['verification_steps'] or 0) for r in data['002-observe.csv'])} 比對重演步",
              f"{sum(int(r['frames'] or 0) for r in data['002-verify.csv'])} 幀一致",
              f"{sum(int(r['scalar_transitions'] or 0) for r in data['002-verify.csv'])} 逐格轉移",
              f"{places(cpu[0], 2)} CPU 秒。獨立驗證", f"{places(cpu[1], 2)} CPU 秒。合計",
              f"合計 {places(round(sum(cpu), 6), 2)} CPU 秒"]
    claims += [f"| {k} | {r['first_repeat']} | {r['entry']} | {r['period']} |"
               for k, r in observed.items() if label(k) == "late"]
    return problems + quoted(data["002-results.md"], claims), mine


def grid_panel(rows, name, rules, seeds, problems):
    """Rule R and seed S of every key follow one crossed table, with one scalar check per rule."""
    found = {}
    wanted = [f"R{r:02}-S{s}" for r in range(1, rules + 1) for s in range(1, seeds + 1)]
    if [row[name] for row in rows] != wanted:
        problems.append("panel: cases are not the registered rules by seeds")
        return
    for row in rows:
        for part, value in zip(row[name].split("-"), (row["rule"], row["seed"])):
            if found.setdefault(part, value) != value:
                problems.append(f"{row[name]}: panel: {part} is used for two different values")
    if len(set(found.values())) != rules + seeds:
        problems.append("panel: a rule or seed is used twice")
    checks = Counter(row["rule"] for row in rows if row["scalar_check"])
    if set(checks.values()) != {1} or len(checks) != rules:
        problems.append("panel: every rule needs exactly one detailed check")


# ---- EXP-003: 256 pairs at three densities ----

def check_003(data):
    problems, end, results, cells = [], 1024, {}, GRID[0] * GRID[1]
    pairs = data["003-panel.json"]["pairs"]
    grid_panel(pairs, "pair", 32, 8, problems)
    known = {f"{p['pair']}-{level}": (p, level) for p in pairs for level in LEVELS3}
    starts = start_counts(tuple(dict.fromkeys(p["seed"] for p in pairs)), tuple(LEVELS3.values()), cells)
    lines = data["003-results.csv"]
    found = roster(lines, lambda r: f"{r['pair']}-{r['level']}", known, problems)
    for key, line in found.items():
        (pair, level), row = known[key], Row(line, key, problems)
        done = line["status"] == "done"
        if done or line["world"]:  # This export also shows observations that were never verified.
            row.same("world", identity("2d", pair["rule"], pair["seed"], LEVELS3[level], GRID),
                     "not the identity of this rule, seed and density")
        batch_costs(row, done)
        if not done:
            unfinished(row, ("frames", "cells"))
            continue
        row.same("actual_steps", end, "incomplete window")
        row.same("frames", end + 1, "incomplete verification")
        row.same("cells", 64 if pair["scalar_check"] else 0)
        row.digest("stream_sha256")
        cycle = row.cycle(end)
        final = ending(row, cells, starts[pair["seed"], LEVELS3[level]], cycle, end)
        results[pair["pair"], level] = dict(cycle=cycle, final_on=final)
    for column in ("world", "stream_sha256"):
        unique(lines, column, problems)
    problems += controls_003(data["003-controls.json"], pairs)
    if problems:
        return problems, None
    mine = summary_003(pairs, results, end)
    problems += differ(mine, data["003-analysis.json"], "analysis")
    totals = {c: round(sum(float(r[c]) for r in lines), 6) for c in COSTS[2:5]}
    if totals["observe_cpu_s"] + totals["verify_cpu_s"] > 1200:
        problems.append("table: cpu: exceeds the registered 1200")
    hit, n = mine["detected"], len(pairs)
    claims = [f"低密度檢出 {hit['low']}／{n}，原密度 {hit['base']}／{n}，高密度 {hit['high']}／{n}",
              f"| 觀測 | {len(results)} | {places(totals['observe_cpu_s'], 2)} |",
              f"| 查證 | {len(results)} | {places(totals['verify_cpu_s'], 2)} |"]
    for name, part in (("low − base（主要）", mine["primary"]), ("high − base（次要）", mine["secondary"])):
        mean = places(part["mean"], 1, True) if part["mean"] else "0"
        claims.append(f"| {name} | {mean} | {part['positive']}／{part['negative']}／{part['zero']} |")
    claims += end_rows(mine["exploratory"]["end_state"], tuple(LEVELS3), "全空且不動")
    return problems + quoted(data["003-results.md"], claims), mine


def controls_003(document, pairs):
    wanted = {f"{p['pair']}-{level}" for p in pairs if p["scalar_check"] for level in LEVELS3}
    problems = [f"{k}: controls: unexpected or missing case" for k in wanted ^ set(document["cases"])]
    for key, values in document["cases"].items():
        if set(values) != {"right_law", "dead_border", "other_density"} or values["right_law"] is not None:
            problems.append(f"{key}: controls: the right law must be accepted, two wrong ones reported")
        for name, tick in values.items():
            if tick is not None and (type(tick) is not int or not 0 <= tick <= document["steps"]):
                problems.append(f"{key}: controls: {name} has an impossible step {tick!r}")
    return problems


def summary_003(pairs, results, end):
    def hit(pair, level, window=end):
        found = results.get((pair["pair"], level))
        return None if found is None else found["cycle"] is not None and found["cycle"][0] <= window

    def contrast(level, window=end):
        rules, seeds, missing = Counter(), Counter(), []
        for p in pairs:
            a, b = hit(p, level, window), hit(p, "base", window)
            if None in (a, b):
                missing.append(p["pair"])
                continue
            rules[p["rule"]] += a - b
            seeds[str(p["seed"])] += a - b
        values, total = list(rules.values()), sum(rules.values())
        whole = not missing
        return dict(level=level, complete=whole, missing=missing, by_rule=dict(rules),
                    by_seed=dict(seeds), mean=total / len(rules) if whole else None,
                    positive=sum(v > 0 for v in values), negative=sum(v < 0 for v in values),
                    zero=values.count(0),
                    supported=(total > max(0, *values, *seeds.values())) if whole else None)

    def left_out(part):
        if not part["complete"]:
            return None
        rules, seeds = part["by_rule"].values(), part["by_seed"].values()
        total = sum(rules)
        return dict(rule=[(total - max(rules)) / (len(rules) - 1), (total - min(rules)) / (len(rules) - 1)],
                    seed=[(total - max(seeds)) / len(rules), (total - min(seeds)) / len(rules)])

    def pairing(level):
        both = Counter((hit(p, level), hit(p, "base")) for p in pairs)
        return dict(both=both[True, True], only_level=both[True, False], only_base=both[False, True],
                    neither=both[False, False])

    def states(level):
        found = [results.get((p["pair"], level)) for p in pairs]
        return dict(Counter("missing" if r is None else kind(r) for r in found))

    def detected(window=end):
        return {level: sum(hit(p, level, window) is True for p in pairs) for level in LEVELS3}

    main = dict(primary=contrast("low"), secondary=contrast("high"))
    return dict(
        experiment="EXP-003", end=end, missing=len(pairs) * len(LEVELS3) - len(results),
        detected=detected(), **main, exploratory=dict(
            note="Not preregistered. Describes this panel and cannot change the verdict.",
            leave_one_out={name: left_out(part) for name, part in main.items()},
            discordance={level: pairing(level) for level in ("low", "high")},
            windows={str(w): dict(detected=detected(w), mean={
                level: contrast(level, w)["mean"] for level in ("low", "high")}) for w in (64, 256, 512, end)},
            end_state={level: states(level) for level in LEVELS3}))


def batch_costs(row, done):
    for column in COSTS[:2]:
        attempts(row, column, done)
    for column in COSTS[2:5]:
        row.cost(column)
    if done or row.line["peak_bytes"]:
        row.whole("peak_bytes", 1)


def end_rows(states, levels, empty):
    names = dict(fixed_empty=empty, fixed_nonempty="非空且不動", period_2="週期 2",
                 period_3_or_more="週期 3 以上", not_detected="1024 步內未檢出")
    return [f"| {text} | " + " | ".join(str(states[level].get(name, 0)) for level in levels) + " |"
            for name, text in names.items()]


# ---- EXP-004: 288 rules, three sizes, four seeds each ----

def check_004(data):
    problems, end, results = [], 1024, {}
    cases = data["004-panel.json"]["cases"]
    panel_004(data["004-panel.json"], data["004-calibration.json"], problems)
    known, lines = {c["key"]: c for c in cases}, data["004-results.csv"]
    starts = {level: start_counts(tuple(c["seed"] for c in cases if c["level"] == level), (CUTOFF4,),
                                  math.prod(shape)) for level, shape in SHAPES4.items()}
    found = roster(lines, lambda r: r["key"], known, problems)
    for key, line in found.items():
        case, row = known[key], Row(line, key, problems)
        for column in ("rule", "level", "seed"):
            row.same(column, case[column])
        done = line["status"] == "done"
        batch_costs(row, done)
        if not done:
            unfinished(row, ("world", *COLUMNS["004-results.csv"][12:]))
            continue
        shape, level = SHAPES4[case["level"]], case["level"]
        row.same("world", identity("3d", case["rule"], case["seed"], CUTOFF4, shape),
                 "not the identity of this rule, seed and shape")
        row.same("actual_steps", end, "incomplete window")
        row.same("frames", end + 1, "incomplete verification")
        row.same("scalar_steps", 4 if case["detailed"] else 0)
        row.digest("stream_sha256")
        cycle = row.cycle(end)
        row.same("repeated", int(cycle is not None), "disagrees with the cycle columns")
        final = ending(row, math.prod(shape), starts[level][case["seed"], CUTOFF4], cycle, end)
        for name in CONTROLS4:
            if not case["detailed"]:
                row.same(name, "", "this case has no controls")
            elif line[name] != "same":  # Only another start can already differ at step 0.
                row.whole(name, 0 if name == "other_start" else 1, 64)
        results[key] = dict(cycle=cycle, final_on=final)
    for column in ("world", "stream_sha256"):
        unique(lines, column, problems)
    problems += batch_ledger(data["004-ledger.json"], lines, 1200)
    if problems:
        return problems, None
    if len(results) < len(cases):
        claimed = data["004-analysis.json"]
        parts = [claimed["primary"], *claimed["secondary"].values()]
        if claimed["missing"] != len(cases) - len(results) or any(p["complete"] for p in parts):
            problems.append("analysis: missing cases are not reported as missing")
        return problems, None
    mine = summary_004(cases, lines, end)
    problems += differ(mine, data["004-analysis.json"], "analysis")
    return problems + quoted(data["004-results.md"], claims_004(data, mine, results)), mine


def panel_004(panel, calibration, problems):
    cases = panel["cases"]
    wanted = [f"R{r:03}-S{s}-{level}" for r in range(1, 289) for s in range(1, 5) for level in SHAPES4]
    if [c["key"] for c in cases] != wanted or any(c["key"].split("-")[2] != c["level"] for c in cases):
        problems.append("panel: cases are not the registered rules by seeds by sizes")
    if ({k: tuple(v) for k, v in panel["shapes_zyx"].items()} != SHAPES4
            or (panel["cutoff"], panel["end"]) != (CUTOFF4, 1024)):
        problems.append("panel: shape, density or horizon differs from the design")
    rules = defaultdict(set)
    for c in cases:
        rules[c["key"][:4]].add(c["rule"])
    names = {rule for group in rules.values() for rule in group}
    if any(len(group) != 1 for group in rules.values()) or len(names) != 288:
        problems.append("panel: a rule number stands for no rule, two rules or a repeated rule")
    if len({c["seed"] for c in cases}) != len(cases):
        problems.append("panel: a seed is used twice")
    if names & {row["rule"] for part in ("probe", "calibration") for row in calibration[part]}:
        problems.append("panel: a calibration rule is in the formal sample")
    picked = Counter((c["key"][:4], c["key"][5:7]) for c in cases if c["detailed"])
    if set(picked.values()) != {3} or len(picked) != 288 or len({r for r, _ in picked}) != 288:
        problems.append("panel: every rule needs one detailed seed at all three sizes")


def batch_ledger(ledger, lines, limit):
    """The ledger summary and the table describe the same attempts. A stop may come before any memory reading."""
    problems, use = [], defaultdict(lambda: [0, 0.0, 0.0])
    for entry in ledger["use"]:
        if (type(entry["attempts"]) is not int or entry["attempts"] < 1
                or not all(isinstance(entry[k], (int, float)) and math.isfinite(entry[k]) and entry[k] >= 0
                           for k in ("cpu_s", "elapsed_s", "peak_bytes")
                           if (k, entry["status"], entry[k]) != ("peak_bytes", "stopped", None))):
            problems.append(f"ledger: {entry['phase']} {entry['status']}: impossible use")
            return problems
        for i, name in enumerate(("attempts", "cpu_s", "elapsed_s")):
            use[entry["phase"]][i] += entry[name]
    try:
        mine = {phase: [sum(int(r[f"{phase}_attempts"]) for r in lines),
                        sum(float(r[f"{phase}_cpu_s"]) for r in lines)] for phase in ("observe", "verify")}
        elapsed = sum(float(r["elapsed_s"]) for r in lines)
    except ValueError:
        return problems  # Already listed with its case.
    for phase, (count, cpu) in mine.items():
        if use[phase][0] != count:
            problems.append(f"ledger: {phase}: {use[phase][0]} attempts, the table has {count}")
        if abs(use[phase][1] - cpu) > 0.01:
            problems.append(f"ledger: {phase}: {use[phase][1]} CPU seconds, the table has {cpu:.3f}")
    if abs(use["observe"][2] + use["verify"][2] - elapsed) > 0.01:
        problems.append("ledger: elapsed_s: differs from the table")
    if sum(part[1] for part in use.values()) > limit:
        problems.append(f"ledger: cpu_s: exceeds the registered {limit}")
    missing = sum(r["status"] != "done" for r in lines)
    if missing and not ledger["unfinished"]:
        problems.append("ledger: unfinished: missing cases have no recorded stop")
    return problems


def summary_004(cases, lines, end):
    """Totals by the separate program reference/exp004_recheck.py, fed with the table."""
    own = {r["key"]: dict(r, repeated=int(r["repeated"]), final_on=int(r["final_on"]),
                          first_repeat=int(r["first_repeat"]) if r["first_repeat"] else "",
                          period=int(r["period"]) if r["period"] else "") for r in lines}
    mine = again4.analyse(cases, own)
    for part, pair in ((mine["primary"], "size"), (mine["secondary"]["count"], "count"),
                       (mine["secondary"]["form"], "form")):
        part.update(pair=list(again4.PAIRS[pair]), complete=True)
    mine["controls"]["told_apart"]["other_start"] = sum(
        own[c["key"]]["other_start"] != "same" for c in cases if c["detailed"])
    mine["descriptive"]["note"] = "Registered as description. Cannot change a verdict."
    return dict(mine, experiment="EXP-004", end=end, alpha=0.01, margin=0.05, margin_alpha=0.025,
                stake=0.7, missing=0)


def claims_004(data, mine, results):
    """Sentences and table rows of the report, written again from the table."""
    describe, each = mine["descriptive"], len(results) // 3
    hit, sizes = describe["detected"], tuple(SHAPES4)
    small, flat, form = mine["primary"], mine["secondary"]["count"], mine["secondary"]["form"]
    out = [f"small 檢出 {hit['small']}／{each}，flat {hit['flat']}／{each}，base {hit['base']}／{each}"]
    for name, part in (("主要 small 減 base", small), ("次要一 small 減 flat", flat)):
        out.append(f"| {name} | {places(part['mean'], 4, True)} | {part['positive']}／{part['negative']}／"
                   f"{part['zero']} | 符號檢定 p = {short(part['sign_p'])} |")
    out.append(f"| 次要二 flat 減 base | {places(form['mean'], 4, True)} | {form['positive']}／"
               f"{form['negative']}／{form['zero']} | 平均差 ≥ 0.05：p = {short(form['margin_p']['below_upper'])}。"
               f"平均差 ≤ −0.05：p = {short(form['margin_p']['above_lower'])} |")
    out += end_rows(describe["end_state"], sizes, "全滅")
    out += [f"| {w} | " + " | ".join(places(v[k], 4) for k in ("size", "count", "form")) + " |"
            for w, v in describe["windows"].items()]
    told, tested = mine["controls"]["told_apart"], mine["controls"]["cases"]
    texts = ("開放邊界", "改變鄰居數 4 的出生", "出生區間上緣多一格", "換一顆種子")
    out += [f"| {text} | {told[name]} | {tested - told[name]} |" for name, text in zip(CONTROLS4, texts)]
    use = {(u["phase"], u["status"]): u for u in data["004-ledger.json"]["use"]}
    for phase, text in (("observe", "觀測"), ("verify", "查證")):
        u = use[phase, "done"]
        out.append(f"| {text} | {u['attempts']} | {places(u['cpu_s'], 2)} | {places(u['elapsed_s'], 2)} |")
    out.append(f"合計 {places(round(sum(u['cpu_s'] for u in use.values()), 6), 1)} CPU 秒")
    rate = {level: [int(r["initial_on"]) / math.prod(SHAPES4[level]) for r in data["004-results.csv"]
                    if r["level"] == level] for level in sizes}
    ends = {k: f"{places(100 * min(v), 1)}% 至 {places(100 * max(v), 1)}%" for k, v in rate.items()}
    out.append(f"small 的實際初始開啟率介於 {ends['small']}，flat 為 {ends['flat']}，base 為 {ends['base']}")
    return out + moved_004(data, results)


def moved_004(data, results):
    """End states by rule group, the part an earlier draft of the report got wrong."""
    counts = defaultdict(lambda: {"small": Counter(), "base": Counter()})
    for case in data["004-panel.json"]["cases"]:
        if case["level"] != "flat":
            counts[case["rule"]][case["level"]][kind(results[case["key"]])] += 1
    groups = {True: Counter(), False: Counter()}
    for c in counts.values():
        up = c["base"]["not_detected"] > c["small"]["not_detected"]
        groups[up]["rules"] += 1
        for name in ("fixed_empty", "fixed_nonempty", "period_2", "period_3_or_more"):
            groups[up]["cycle" if name.startswith("period") else name] += c["small"][name] - c["base"][name]
    out = []
    for up, text in ((True, "檢出增加的"), (False, "其餘")):
        g = groups[up]
        values = [g["fixed_empty"], g["fixed_nonempty"], g["cycle"]]
        shown = [f"{v:+}".replace("-", "−") if v else "0" for v in (*values, sum(values))]
        out.append(f"| {text} {g['rules']} 條 | {' | '.join(shown)} |")
    return out


# ---- EXP-005: 64 parameter sets, two start grains, two seeds, two time steps ----

def field_identity(case, substeps):
    """SHA-256 of the canonical field document. Copied from the frozen lab/field.py, not derived independently."""
    document = dict(
        schema=1, engine="field-1", family="reaction-diffusion-2d", family_version=1,
        parameters_millionths=dict(diffusion_u=again5.DIFFUSION[0], diffusion_v=again5.DIFFUSION[1],
                                   feed=case["feed"], kill=case["kill"]),
        seed=case["seed"], shape_yx=[again5.SIDE] * 2, dtype="float64",
        encoding="species-u-v row-major little-endian ieee754", boundary="periodic",
        laplacian="five-point, unit spacing", integrator="classical runge-kutta 4", tick_time=1,
        substeps=substeps, update="synchronous",
        initialization=dict(generator="xorshift32", shift_order=["left 13", "right 17", "left 5"],
                            order="blocks of u row-major, then of v, advance before use",
                            value="draw / 2^32", grain=again5.GRAINS[case["level"]]))
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_005(data):
    """Measured numbers against bounds they must obey, then every total rebuilt by reference/exp005_recheck.py."""
    problems, results, cases = [], {}, data["005-panel.json"]["cases"]
    panel_005(data["005-panel.json"], data["005-calibration.json"], problems)
    known, lines = {c["key"]: c for c in cases}, data["005-results.csv"]
    for key, line in roster(lines, lambda r: r["key"], known, problems).items():
        case, row = known[key], Row(line, key, problems)
        for column in again5.IDENTITY:
            row.same(column, case[column])
        done = line["status"] == "done"
        batch_costs(row, done)
        if not done:
            unfinished(row, ("step_world", "half_world", *again5.MEASURED, "stream_sha256"))
            continue
        for run, substeps in again5.RUNS.items():
            row.same(f"{run}_world", field_identity(case, substeps), "not the identity of this case and step")
        row.same("actual_steps", again5.END, "incomplete window")
        row.digest("stream_sha256")
        wanted = [c for c in again5.MEASURED if c not in ("actual_steps", "split_tick", *again5.CONTROLS)]
        found = {c: row.cost(c) for c in wanted}
        for name in again5.CONTROLS:
            found[name] = row.cost(name) if case["detailed"] else row.same(name, "", "this case has no controls") or ""
        found["split_tick"] = row.whole("split_tick", 1, again5.END) if line["split_tick"] else ""
        if None in found.values():
            continue
        bounds_005(row, case, found)
        results[key] = found
    unique(lines, "stream_sha256", problems)
    problems += batch_ledger(data["005-ledger.json"], lines, 2700)
    if problems:
        return problems, None
    mine = again5.analyse(cases, results)
    mine["descriptive"]["note"] = "Registered as description. Cannot change a verdict."
    problems += differ(mine, data["005-analysis.json"], "analysis")
    return problems + quoted(data["005-results.md"], claims_005(data, mine)), mine


def bounds_005(row, case, found):
    """Limits that hold for any two fields, whatever the dynamics."""
    gap, near = found["halving_gap"], 1e-12
    begin = float(again5.start(case["seed"], case["level"])[1].std())
    for run in again5.RUNS:
        if abs(found[f"{run}_spread_0"] - begin) > near:
            row.bad(f"{run}_spread_0", "not the spread of this start")
    for column, value in found.items():
        if "spread" in column and value > 1:
            row.bad(column, "larger than any concentration allows")
    for tick in again5.SNAPSHOTS:
        if abs(found[f"step_spread_{tick}"] - found[f"half_spread_{tick}"]) > gap + near:
            row.bad(f"half_spread_{tick}", "further from the other step than halving_gap allows")
    if abs(found[f"half_spread_{again5.END}"] - found["reference_spread"]) > found["reference_gap"] + near:
        row.bad("reference_spread", "further from the run than reference_gap allows")
    if (found["split_tick"] == "") != (gap <= again5.TOLERANCE):
        row.bad("split_tick", "disagrees with halving_gap")
    if found["split_tick"] == "" and found["reference_gap"] > again5.TOLERANCE:
        row.bad("reference_gap", "should have stopped the batch")


def panel_005(panel, calibration, problems):
    cases = panel["cases"]
    wanted = [f"P{p:03}-S{s}-{level}" for p in range(1, 65) for s in (1, 2) for level in again5.GRAINS]
    if [c["key"] for c in cases] != wanted or any(f"P{c['set']:03}" != c["key"][:4] or c["key"].split("-")[2]
                                                 != c["level"] for c in cases):
        problems.append("panel: cases are not the registered settings by seeds by grains")
    settings = defaultdict(set)
    for c in cases:
        settings[c["set"]].add((c["feed"], c["kill"]))
    pairs = {pair for group in settings.values() for pair in group}
    if any(len(group) != 1 for group in settings.values()) or len(pairs) != 64:
        problems.append("panel: a setting number stands for no setting, two or a repeated one")
    if len({c["seed"] for c in cases}) != len(cases):
        problems.append("panel: a seed is used twice")
    if pairs & {(c["feed"], c["kill"]) for c in calibration["cases"]}:
        problems.append("panel: a calibration setting is in the formal sample")
    if set(Counter((c["set"], c["level"]) for c in cases if c["detailed"]).values()) != {1}:
        problems.append("panel: every setting and grain needs one detailed case")


VERDICTS = dict(supported="支持", contradicted="相反", undecided="未定", depends_on_time_step="取決於步長",
                not_computed="不計算")


def sign_row(name, part):
    return (f"| {name} | {places(part['mean'], 4, True)} | {part['positive']}／{part['negative']}／{part['zero']} | "
            f"{short(part['sign_p'])} | {VERDICTS[part['verdict']]} |")


def use_rows(ledger):
    """Finished work by phase, and everything that was paid for."""
    use = {(u["phase"], u["status"]): u for u in ledger["use"]}
    out = [f"| {text} | {use[phase, 'done']['attempts']} | {places(use[phase, 'done']['cpu_s'], 2)} | "
           f"{places(use[phase, 'done']['elapsed_s'], 2)} |" for phase, text in (("observe", "觀測"), ("verify", "查證"))]
    return out + [f"合計 {places(round(sum(u['cpu_s'] for u in use.values()), 6), 1)} CPU 秒"]


def claims_005(data, mine):
    """Table rows of the report, written again from the table."""
    shown, numbers, told = mine["descriptive"], mine["numerics"], mine["controls"]
    out = [f"總判定：{VERDICTS[mine['verdict']]}"]
    if mine["primary"]["complete"]:
        out += [sign_row("每步 4 小步", mine["primary"]), sign_row("每步 8 小步", mine["halved"])]
        out += [sign_row(f"門檻 {bar}", part) for bar, part in shown["other_bars"].items()]
        out.append(sign_row("第 256 步", shown["tick_256"]))
    out += [f"| {level} | {v['step']} | {v['half']} |" for level, v in shown["structured"].items()]
    out += [f"| 步長減半差超過 0.001 | {numbers['beyond_tolerance']} |",
            f"| 減半後改變結構分類 | {numbers['class_changed_by_halving']} |",
            f"| 換成獨立參照後改變結構分類 | {numbers['class_changed_by_reference']} |",
            f"| 缺失 | {mine['missing']} |"]
    out += [f"| {text} | {told['told_apart'][name]} | {told['cases'] - told['told_apart'][name]} |"
            for name, text in zip(again5.CONTROLS, ("封閉邊界", "k 增加 0.001", "換一顆種子"))]
    return out + use_rows(data["005-ledger.json"])


# ---- EXP-006: 512 rules, three networks of equal size, four seeds each ----

def check_006(data):
    from lab.exp006 import world  # Identities come from the frozen class. They are not checked independently.
    problems, results, cases = [], {}, data["006-panel.json"]["cases"]
    panel_006(data["006-panel.json"], data["006-calibration.json"], problems)
    known, lines, end = {c["key"]: c for c in cases}, data["006-results.csv"], again6.END
    starts = start_counts(tuple(c["seed"] for c in cases), (again6.CUTOFF,), again6.NODES)
    for key, line in roster(lines, lambda r: r["key"], known, problems).items():
        case, row = known[key], Row(line, key, problems)
        for column in again6.IDENTITY:
            row.same(column, again6.text(case[column]))
        done = line["status"] == "done"
        batch_costs(row, done)
        if not done:
            unfinished(row, ("world", *again6.MEASURED))
            continue
        row.same("world", world(case).world_id, "not the identity of this case")
        row.same("actual_steps", end, "incomplete window")
        row.same("frames", end + 1, "incomplete verification")
        row.digest("stream_sha256")
        cycle = row.cycle(end)
        row.same("repeated", int(cycle is not None), "disagrees with the cycle columns")
        final = ending(row, again6.NODES, starts[case["seed"], again6.CUTOFF], cycle, end)
        parts = row.whole("components", 1, 1 if case["level"] == "lattice" else again6.NODES)
        degree = row.whole("largest_degree", 8, again6.NODES - 1)
        if case["level"] != "random" and degree not in (8, None):
            row.bad("largest_degree", "this network gives every node eight neighbours")
        for name in again6.CONTROLS:
            if not case["detailed"]:
                row.same(name, "", "this case has no controls")
            elif line[name] != "same":  # Only another start can already differ at step 0.
                row.whole(name, 0 if name == "other_start" else 1, again6.CONTROL_STEPS)
        first, entry, period = cycle or ("", "", "")
        results[key] = dict(first_repeat=first, entry=entry, period=period, final_on=final, components=parts,
                            repeated=int(cycle is not None), **{c: line[c] for c in again6.CONTROLS})
    for column in ("world", "stream_sha256"):
        unique(lines, column, problems)
    problems += batch_ledger(data["006-ledger.json"], lines, 3600)
    if problems:
        return problems, None
    mine = again6.analyse(cases, results)
    mine["descriptive"]["note"] = data["006-analysis.json"]["descriptive"].get("note")
    problems += differ(mine, data["006-analysis.json"], "analysis")
    return problems + quoted(data["006-results.md"], claims_006(data, mine)), mine


def panel_006(panel, calibration, problems):
    cases = panel["cases"]
    groups, rules = Counter((c["rule"], c["level"]) for c in cases), defaultdict(set)
    for c in cases:
        rules[c["key"].split("-")[0]].add(c["rule"])
    if len(cases) != 6144 or len({c["key"] for c in cases}) != 6144 or len(groups) != 1536 or set(groups.values()) != {4}:
        problems.append("panel: cases are not the registered rules by seeds by networks")
    if len(rules) != 512 or any(len(group) != 1 for group in rules.values()):
        problems.append("panel: a rule number stands for no rule, two rules or a repeated rule")
    if len({c["seed"] for c in cases}) != len(cases):
        problems.append("panel: a seed is used twice")
    if {c["rule"] for c in cases} & {c["rule"] for c in calibration["cases"]}:
        problems.append("panel: a calibration rule is in the formal sample")


def claims_006(data, mine):
    """Table rows of the report, written again from the table."""
    shown, told = mine["descriptive"], mine["controls"]
    out = []
    for name, part in (("主要 rewired 減 random", mine["primary"]), ("次要 rewired 減 lattice", mine["secondary"])):
        if part["complete"]:
            out.append(sign_row(name, part))
    out += end_rows(shown["end_state"], again6.LEVELS, "全滅")
    if mine["primary"]["complete"] and mine["secondary"]["complete"]:
        out += [f"| {w} | " + " | ".join(places(v[k], 4) for k in ("degrees", "grid", "both")) + " |"
                for w, v in shown["windows"].items()]
    out.append("| 不連通的網路 | " + " | ".join(str(shown["disconnected"][level]) for level in again6.LEVELS) + " |")
    texts = ("少一條邊", "換一張網路", "改變鄰居數 2 的出生", "換一顆種子")
    out += [f"| {text} | {told['told_apart'][name]} | {told['cases'] - told['told_apart'][name]} |"
            for name, text in zip(again6.CONTROLS, texts)]
    return out + [f"| 缺失 | {mine['missing']} |", *use_rows(data["006-ledger.json"])]


CHECKS = {"EXP-002": check_002, "EXP-003": check_003, "EXP-004": check_004, "EXP-005": check_005,
          "EXP-006": check_006}


# ---- files, history, ledger and replay ----

def registry(root=ROOT):
    return tomllib.loads((root / DOCS / "evidence.toml").read_text(encoding="utf-8"))


def fingerprints(name, root=ROOT):
    """Published files, and every source file as it was in the preregistered commit."""
    entry, problems = registry(root)[name], []
    for file, expected in entry["files"].items():
        path = root / DOCS / file
        if not path.is_file():
            problems.append(f"{file}: file: missing")
        elif sha256(path.read_bytes()).hexdigest() != expected:
            problems.append(f"{file}: fingerprint: changed since publication")
    return problems


def frozen(name, root=ROOT):
    """None without the history. The design and its sources must be what the freeze commit holds."""
    commit, page = registry(root)[name]["freeze"], f"{DOCS}/{name[4:]}.md"

    def then(path):
        return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=root, capture_output=True)

    design = then(page)
    if design.returncode:
        return None
    problems = [] if design.stdout == (root / page).read_bytes() else [f"{page}: design: changed after the freeze"]
    listed = re.findall(r"^([0-9a-f]{64})  (\S+)$", design.stdout.decode("utf-8"), re.M)
    if not listed:
        problems.append(f"{page}: design: lists no fingerprints")
    return problems + [f"{path}: fingerprint: not what the design froze" for digest, path in listed
                       if sha256(then(path).stdout).hexdigest() != digest]


def load(name, root=ROOT):
    """Parsed public files by name, with the problems met while reading."""
    data, problems = {}, []
    for file in registry(root)[name]["files"]:
        try:
            text = (root / DOCS / file).read_bytes().decode("utf-8")
            data[file] = (table(text, file, problems) if file.endswith(".csv")
                          else json.loads(text) if file.endswith(".json") else text)
        except (OSError, ValueError) as error:
            problems.append(f"{file}: unreadable: {error}")
    return data, problems


def examine(name, data):
    """Problems of already loaded data, and the summary rebuilt from it when there are none."""
    try:
        problems, summary = CHECKS[name](data)
        return problems, None if problems else summary
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        return [f"{name}: structure: {type(error).__name__} {error}"], None


def trusted(name, root=ROOT):
    """Entry point for later analyses: the data and rebuilt summary, or a ValueError."""
    data, problems = load(name, root)
    problems += fingerprints(name, root)
    summary = None
    if not problems:
        problems, summary = examine(name, data)
    if problems:
        raise ValueError(f"{name} cannot be used: " + "; ".join(problems[:5]))
    return data, summary


def against_ledger(name, data, folder):
    """The table against the stored digests of every frame. The ledger is opened read-only."""
    lines = data[f"{name[4:]}-results.csv"]
    problems = []
    with closing(sqlite3.connect((Path(folder).resolve() / "ledger.db").as_uri() + "?mode=ro",
                                 uri=True)) as db:
        stored = {key: (record, stream) for key, record, stream in
                  db.execute("SELECT key,record,stream FROM observations")}
    for line in lines:
        key = line.get("key") or f"{line['pair']}-{line['level']}"
        if line["status"] != "done":
            continue
        if key not in stored:
            problems.append(f"{key}: ledger: no observation")
            continue
        record, stream = json.loads(stored[key][0]), stored[key][1]
        cycle = record["cycle"] or {}
        public = {k: line[k] for k in ("world", "stream_sha256", "initial_on", "final_on",
                                       "first_repeat", "entry", "period")}
        mine = dict(world=record["world"], stream_sha256=sha256(stream).hexdigest(),
                    initial_on=record["initial_on"], final_on=record["final_on"],
                    **{k: cycle.get(k, "") for k in ("first_repeat", "entry", "period")})
        problems += [f"{key}: {k}: differs from the ledger" for k, v in mine.items() if str(v) != public[k]]
        if len(stream) != 32 * (int(line["actual_steps"]) + 1):
            problems.append(f"{key}: ledger: incomplete frames")
    return problems


def replayed(name, data, rules):
    """Simulate the first rules again with a program that imports nothing from this project."""
    lines = data[f"{name[4:]}-results.csv"]
    if name == "EXP-003":
        pairs = data["003-panel.json"]["pairs"]
        chosen = list(dict.fromkeys(p["rule"] for p in pairs))[:rules]
        wrong, _ = again3.recheck([p for p in pairs if p["rule"] in chosen],
                                  {(r["pair"], r["level"]): r for r in lines})
        return [f"{key}: replay: differs from the table" for key in wrong]
    cases = data["004-panel.json"]["cases"]
    chosen = list(dict.fromkeys(c["rule"] for c in cases))[:rules]
    cases = [c for c in cases if c["rule"] in chosen]
    own = again4.work(cases)
    return ["replay: " + line for line in again4.compare(cases, [r for r in lines if r["rule"] in chosen], own)]


def main(args):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    options = {"--ledger": None, "--replay": None}
    for option in options:
        if option in args:
            at = args.index(option)
            options[option] = args[at + 1]
            del args[at:at + 2]
    names = args or list(CHECKS)
    if set(names) - set(CHECKS) or any(options.values()) and (len(names) != 1 or names[0] not in ("EXP-003", "EXP-004")):
        raise SystemExit(__doc__)
    failed = False
    for name in names:
        data, problems = load(name)
        problems += fingerprints(name)
        if not problems or all("fingerprint" in p for p in problems):
            problems += examine(name, data)[0]
        history = frozen(name)
        problems += history or []
        if not problems and options["--ledger"]:
            problems += against_ledger(name, data, options["--ledger"])
        if not problems and options["--replay"]:
            problems += replayed(name, data, int(options["--replay"]))
        print(f"{name} " + (f"拒絕，共 {len(problems)} 項問題" if problems else "通過")
              + ("，沒有 Git 歷史，未核對凍結程式" if history is None else ""))
        for line in problems[:40]:
            print("  " + line)
        failed |= bool(problems)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
