"""Read-only windows into archived runs and registered experiments.

A request copies what it needs in one short read transaction, closes the database, and only
then recomputes frames. A viewer can therefore never hold up the writer, and a slow screen
cannot turn into a recorded retry. Nothing here opens a database for writing, and the batch
lock files are never touched.

A registered case is recomputed only after it has been observed: a published result row, or
an observation in a local ledger. Looking never evaluates an unseen formal world.
"""
import base64
from collections import OrderedDict
from contextlib import closing
import csv
from dataclasses import replace
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sqlite3
from threading import Lock
from time import time

from fastapi import APIRouter, HTTPException
import numpy as np

from . import archive_reader as reader, plans, trace, worlds
from .density import DensityWorld
from .field import FieldWorld
from .graph import GraphWorld
from .volume import VolumeWorld
from .world_spec import WorldSpec

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
KINDS = {FieldWorld: "field", GraphWorld: "graph", VolumeWorld: "volume"}  # Others are flat grids.
FIELD_TOP = {"visible": 0.5, "hidden": 1.0}  # Screen brightness only. The state is not clipped.
REACH = 4096      # Most steps one request may recompute before its first frame.
LONGEST = 8192    # Longest window one full recomputation may cover.
DRAWN_EDGES = 8192
PAGE = 30


# ---------------------------------------------------------------- registered experiments

def numbers():
    """Every experiment number that has a file. Nothing is listed by hand."""
    return sorted({p.name[:3] for p in DOCS.glob("[0-9][0-9][0-9]*") if p.is_file()})


def number_of(name):
    if name.startswith("EXP-") and name[4:] in numbers():
        return name[4:]
    raise HTTPException(404, "Unknown experiment")


def results(number):
    """The public table as {key: row}. A missing table means no published result at all."""
    for stem in ("results", "observe"):
        path = DOCS / f"{number}-{stem}.csv"
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as file:
                return path.name, {row.get("key") or row.get("case")
                                   or f"{row['pair']}-{row['level']}": row
                                   for row in csv.DictReader(file)}
    return None, {}


def _panel(number):
    return json.loads((DOCS / f"{number}-panel.json").read_text(encoding="utf-8"))


def _single(build):
    return lambda row: [("", build(row))]


def _exp002():
    rows = {row["case"]: dict(row, key=row["case"]) for row in _panel("002")["cases"]}
    return rows, _single(lambda r: WorldSpec(r["rule"], r["seed"])), 4096


def _exp003():
    from . import exp003, exp003_batch
    rows = {r["key"]: r for r in exp003_batch.cases(_panel("003")["pairs"])}
    return rows, _single(lambda r: DensityWorld(r["rule"], r["seed"], r["cutoff"])), exp003.END


# The two batches that predate the shared interface. Later ones offer cases, world and END.
EARLY = {"002": _exp002, "003": _exp003}
_plans = {}


def plan(number):
    """(cases by key, variants of a row, end), or a ValueError that says why not."""
    path = DOCS / f"{number}-panel.json"
    mark = number, path, path.stat().st_mtime_ns if path.is_file() else None
    if mark not in _plans:
        try:
            if number in EARLY:
                found = EARLY[number]()
            else:
                module = importlib.import_module(f"lab.exp{number}")
                rows = {row["key"]: row for row in module.cases()}
                halves = getattr(module, "SUBSTEPS", None)  # One case run at two step sizes.
                if halves:
                    def variants(row, module=module, halves=halves):
                        return [(f"每步 {n} 小步", module.world(row, n)) for n in halves]
                else:
                    variants = _single(module.world)
                found = rows, variants, module.END
        except (OSError, KeyError, TypeError, AttributeError, ImportError, ValueError) as error:
            raise ValueError(f"Cannot rebuild this panel: {error}") from error
        _plans[mark] = found
    return _plans[mark]


# ---------------------------------------------------------------- local ledgers (never written)

def ledger_path(roots, number):
    for root in roots():
        path = Path(root) / f"exp{number}" / "ledger.db"
        if path.is_file():
            return path


def ledger_query(path, statement, args=()):
    """One short read. None means the ledger cannot be read now, which is not the same as empty."""
    if path is None:
        return None
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True,
                                     timeout=0.2)) as db:
            return db.execute(statement, args).fetchall()
    except sqlite3.Error:
        return None


def progress(roots, number):
    path = ledger_path(roots, number)
    if path is None:
        return None
    rows = ledger_query(path, """SELECT phase,status,count(*),round(total(cpu),3),max(peak)
                                 FROM attempts GROUP BY 1,2 ORDER BY 1,2""")
    if rows is None:
        return dict(readable=False)
    latest = ledger_query(path, """SELECT key FROM attempts WHERE phase='observe' AND
                                   status='done' ORDER BY id DESC LIMIT 1""") or []
    done = {phase: count for phase, status, count, *_ in rows if status == "done"}
    return dict(readable=True, observed=done.get("observe", 0), verified=done.get("verify", 0),
                latest=latest[0][0] if latest else None, written=path.stat().st_mtime,
                use=[dict(zip(("phase", "status", "attempts", "cpu_s", "peak_bytes"), r))
                     for r in rows])


def recorded(roots, number, key):
    found = ledger_query(ledger_path(roots, number),
                         "SELECT record FROM observations WHERE key=?", (key,))
    if not found:
        return None
    try:
        return json.loads(found[0][0])
    except ValueError:
        return None


def standing_of(line, record):
    if line:
        return "published" if line.get("status") == "done" else "missing"
    return "recorded" if record else "unobserved"


# ---------------------------------------------------------------- shared

class Cursor:
    """Last state served for a few worlds, so that playback does not restart from birth."""
    def __init__(self, size=8):
        self.size, self.saved, self.lock = size, OrderedDict(), Lock()

    def best(self, world, base, state, start):
        with self.lock:
            tick, raw = self.saved.get(world.spec.world_id, (-1, b""))
        return (tick, world.decode(raw)) if base < tick <= start else (base, state)

    def keep(self, world, tick, raw):
        with self.lock:
            self.saved[world.spec.world_id] = tick, raw
            self.saved.move_to_end(world.spec.world_id)
            while len(self.saved) > self.size:
                self.saved.popitem(last=False)


def kind(spec):
    return KINDS.get(type(spec), "grid")


def layers(spec):
    """Names of the drawn layer and of the one that is part of the state but not of the picture."""
    if kind(spec) == "field":
        return "v 濃度", "u 濃度"
    if kind(spec) == "graph" and spec.memory:
        return "節點現在的狀態", "前一步的狀態（隱藏層）"
    return "格子狀態", None


def shown(spec, state, layer):
    if layer == "hidden":
        if layers(spec)[1] is None:
            raise ValueError("This world has no hidden layer")
        return state[1] if kind(spec) == "graph" else state[0]
    return state[0] if kind(spec) == "graph" else state[1] if kind(spec) == "field" else state


def picture(world, raws, layer):
    stack = np.stack([shown(world.spec, world.decode(raw), layer) for raw in raws])
    if kind(world.spec) == "field":
        return np.rint(np.clip(stack / FIELD_TOP[layer], 0, 1) * 255).astype(np.uint8).tobytes()
    return np.packbits(stack, axis=None).tobytes()


def describe(world):
    spec = world.spec
    form = kind(spec)
    edges = [list(edge) for edge in spec.edges()] if form == "graph" else []
    visible, hidden = layers(spec)
    law = getattr(spec, "rule", None) or f"F={spec.feed / 1e6:g}　k={spec.kill / 1e6:g}"
    return dict(world=spec.world_id, kind=form,
                shape=list(shown(spec, world.initial(), "visible").shape), rule=law,
                seed=spec.seed, grade=world.grade, encoding=world.encoding,
                layer=visible, hidden=hidden, spec=json.loads(spec.to_bytes()),
                edges=edges[:DRAWN_EDGES], edge_count=len(edges))


def _exists(db, table):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone()


def _standing(db, run, end):
    """What the ledger says about the run right now. Never guessed from elapsed time."""
    if run.tick >= end:
        return "complete", None
    if _exists(db, "failures"):
        failed = db.execute("""SELECT error,retry_at FROM failures WHERE job=? AND tick=?
            ORDER BY attempt DESC LIMIT 1""", (run.job, run.tick)).fetchone()
        if failed:
            return ("stopped" if failed[1] is None else "retrying"), failed[0]
    lease = _exists(db, "writer") and db.execute("SELECT expires FROM writer").fetchone()
    return ("leased" if lease and lease[0] > time() else "waiting"), None


def recompute(world, end):
    """Birth to end with the current engine, plus a series for the chart."""
    series, spreads = [], {}

    def note(tick, state):
        if world.grade == "bitwise":
            series.append(world.active(state))
        else:
            spreads[tick] = float(state[1].std())
            series.append(spreads[tick])

    tick = [0]

    def step(state):
        state = world.step(state)
        tick[0] += 1
        note(tick[0], state)
        return state

    first = world.initial()
    note(0, first)
    if world.grade == "bitwise":
        record, _ = trace.measure(replace(world, step=step, initial=lambda: first),
                                  lambda: None, end)
        cycle = record["cycle"] or {}
        found = dict(initial_on=record["initial_on"], final_on=record["final_on"],
                     first_repeat=cycle.get("first_repeat"), entry=cycle.get("entry"),
                     period=cycle.get("period"), stream_sha256=record["stream_sha256"])
    else:
        state = first
        for _ in range(end):
            state = step(state)
        found = {}  # Tolerance grade: no exact repeat and no digest comparison is claimed.
    every = max(1, end // 256)
    picks = [*range(0, end, every), end]
    return found, spreads, [[i, series[i]] for i in picks]


def compare(line, record, found, spreads, variant):
    """Original table row, original ledger record and the value recomputed now, side by side."""
    rows = []
    for name, now in found.items():
        table = line.get(name) if line else None
        kept = None
        if record:
            kept = (record.get("cycle") or {}).get(name) if name in (
                "first_repeat", "entry", "period") else record.get(name)
        if table is None and kept is None and now is None:
            same = None
        else:
            checks = ([] if table is None else [table == ("" if now is None else str(now))]) + (
                [] if record is None else [kept == now])
            same = all(checks) if checks else None
        rows.append(dict(name=name, table=table, ledger=kept, now=now, same=same))
    run = ("step", "half")[variant] if variant < 2 else None
    for tick, now in spreads.items():
        column = f"{run}_spread_{tick}"
        table = line.get(column) if line else None
        kept = None
        if record and "spread" in record:
            ticks = (0, 16, 64, 256, record.get("actual_steps"))
            if tick in ticks:
                kept = record["spread"][variant][ticks.index(tick)]
        if table or kept is not None:
            old = float(table) if table else kept
            rows.append(dict(name=column, table=table, ledger=kept, now=now, same=None,
                             difference=abs(now - old)))
    return rows


def build(root, roots):
    """root is called on every request, so the data folder can be replaced in tests."""
    router, cursor, busy = APIRouter(prefix="/api/history"), Cursor(), Lock()

    def archive():
        if not (root() / "runs.db").is_file():
            raise HTTPException(404, "No archived runs yet")
        return reader.open_history(root())

    def unreadable(error):
        busy_now = "locked" in str(error) or "busy" in str(error)
        return HTTPException(503, "Archive is busy" if busy_now else "Archive cannot be read")

    def planned(number):
        try:
            return plan(number)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    def case(source, key, variant):
        """A registered case that has already been observed, or a refusal."""
        number = number_of(source)
        rows, variants, end = planned(number)
        if key not in rows:
            raise HTTPException(404, "Unknown case")
        line = results(number)[1].get(key)
        record = recorded(roots, number, key)
        standing = standing_of(line, record)
        if standing == "unobserved":
            raise HTTPException(409, "Not observed yet. The observatory never runs it first")
        choices = variants(rows[key])
        if not 0 <= variant < len(choices):
            raise HTTPException(422, "Unknown variant")
        return number, choices, end, line, record, standing

    @router.get("/runs")
    def runs(after: str = "", experiment: str | None = None, world: str | None = None,
             engine: str | None = None, seed: int | None = None):
        if not (root() / "runs.db").is_file():
            return []
        try:
            with archive() as db:
                if not _exists(db, "observations"):
                    return []
                return reader.page(db, after=after, limit=PAGE, experiment=experiment or None,
                                   world=world or None, engine=engine or None, seed=seed)
        except sqlite3.DatabaseError as error:
            raise unreadable(error) from error

    @router.get("/experiments")
    def experiments():
        out = []
        for number in numbers():
            name, table = results(number)
            item = dict(id=f"EXP-{number}", table=name, published=len(table),
                        ledger=progress(roots, number))
            try:
                rows, _, end = plan(number)
                item.update(replayable=True, cases=len(rows), end=end, reason=None)
            except ValueError as error:
                item.update(replayable=False, cases=None, end=None, reason=str(error))
            out.append(item)
        return out

    @router.get("/experiments/{name}")
    def panel(name: str, after: str = "", find: str = ""):
        number = number_of(name)
        rows, _, _ = planned(number)
        if after and after not in rows:
            raise HTTPException(404, "Unknown case")
        table = results(number)[1]
        observed = ledger_query(ledger_path(roots, number), "SELECT key FROM observations")
        observed = {k for k, in observed or ()}
        out, seen = [], not after
        for key, row in rows.items():
            text = f"{key} {row.get('rule', '')} {row.get('seed', '')}"
            if seen and find.casefold() in text.casefold():
                line = table.get(key)
                out.append(dict(key=key, rule=row.get("rule"), seed=row.get("seed"),
                                level=row.get("level"),
                                first_repeat=line and line.get("first_repeat"),
                                status=standing_of(line, key in observed)))
                if len(out) == PAGE:
                    break
            seen = seen or key == after
        return out

    @router.get("/world")
    def detail(source: str, key: str, variant: int = 0):
        if source != "runs":
            number, choices, end, line, record, standing = case(source, key, variant)
            world = worlds.law(choices[variant][1])
            table = results(number)[0]
            path = ledger_path(roots, number)
            return dict(describe(world), source=source, key=key, tick=end, end=end,
                        state=standing, error=None, replayable=True, phase="registered",
                        variants=[label for label, _ in choices], published=line,
                        table=table if line else None, ledger=record is not None,
                        panel=f"{number}-panel.json",
                        updated=path.stat().st_mtime if path and record else None)
        try:
            with archive() as db:
                try:
                    run = plans.latest(db, key)
                except KeyError as error:
                    raise HTTPException(404, "Unknown run") from error
                base = dict(source=source, key=key, tick=run.tick, attempt=run.attempt,
                            updated=(root() / "runs.db").stat().st_mtime)
                try:
                    spec, plan_ = plans.read_plan(db, key)
                except (ValueError, KeyError, TypeError) as error:
                    # An unknown engine is named, never replaced by a current one.
                    return dict(base, replayable=False, error=str(error), state="unreadable")
                state, error = _standing(db, run, plan_.end)
                saved = None
                if _exists(db, "retention"):
                    saved = db.execute("SELECT tier,reason,digest FROM retention"
                                       " WHERE job=? AND tick=?", (key, run.tick)).fetchone()
        except sqlite3.DatabaseError as error:
            raise unreadable(error) from error
        return dict(base, **describe(worlds.law(spec)), end=plan_.end, phase=plan_.phase,
                    state=state, error=error, replayable=True, variants=[""],
                    saved=dict(saved) if saved else None)

    @router.get("/frames")
    def frames(source: str, key: str, start: int, stop: int, variant: int = 0,
               layer: str = "visible"):
        if layer not in FIELD_TOP:
            raise HTTPException(422, "Unknown layer")
        try:
            reader.interval(start, stop)
            if source == "runs":
                with archive() as db:
                    world, base, state = reader.locate(db, key, start, stop)
            else:
                _, choices, end, *_ = case(source, key, variant)
                if stop > end + 1:
                    raise ValueError("Beyond the registered end")
                world = worlds.law(choices[variant][1])
                base, state = 0, world.initial()
            shown(world.spec, world.initial(), layer)
        except KeyError as error:
            raise HTTPException(404, "Unknown run") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except sqlite3.DatabaseError as error:
            raise unreadable(error) from error
        base, state = cursor.best(world, base, state, start)
        if start - base > REACH:
            raise HTTPException(409, f"No saved state within {REACH} steps before {start}")
        raws = reader.cut(world, base, state, start, stop)
        cursor.keep(world, stop - 1, raws[-1])
        return dict(start=start, size=len(raws), sha256=[sha256(raw).hexdigest() for raw in raws],
                    frames=base64.b64encode(picture(world, raws, layer)).decode("ascii"))

    @router.get("/check")
    def check(source: str, key: str, variant: int = 0):
        number, choices, end, line, record, _ = case(source, key, variant)
        if end > LONGEST:
            raise HTTPException(409, "Window is too long to recompute in the observatory")
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "Another recomputation is running")
        try:
            found, spreads, series = recompute(worlds.law(choices[variant][1]), end)
        finally:
            busy.release()
        return dict(end=end, table=results(number)[0] if line else None,
                    ledger=record is not None, series=series,
                    measure="v 的空間標準差" if spreads else "開啟格數",
                    rows=compare(line, record, found, spreads, variant))

    @router.get("/ledger")
    def ledger(name: str):
        found = progress(roots, number_of(name))
        if found is None:
            raise HTTPException(404, "No local ledger")
        return found

    return router
