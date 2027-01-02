"""Read-only loopback observer. Requested histories are isolated from worker state."""
import base64
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import observatory, research_view
from .engine import FIELD, GRAPH, VOLUME, VERSION, World, graph, replay
from .research import observe, research_card
from .verify import REFERENCE

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("UNIVERSELAB_DATA", ROOT / "data")).resolve()
PRESETS = {
    "orbit": World("B258/S01234567", 33),
    "control": World("B3/S23", 1),
    "volume": World(VOLUME, 7),
    "field": World(FIELD, 3),
    "graph": World(GRAPH, 11),
}
with REFERENCE.open(encoding="utf-8", newline="") as f:
    PRESETS.update({f"p{i:03}": World(row["rule"], int(row["seed"]))
                    for i, row in enumerate(csv.DictReader(f), 1)})

app = FastAPI(title="UniverseLab", version="0.1.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=2)


def query(statement, args=()):
    path = DATA / "lab.sqlite3"
    if not path.is_file():
        return []
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(statement, args)]
    finally:
        db.close()


@app.get("/api/catalog")
def catalog():
    return [{"id": k, "rule": w.rule, "seed": w.seed, "kind": w.kind} for k, w in PRESETS.items()]


@app.get("/api/jobs")
def jobs():
    rows = query("""SELECT id,rule,seed,source,state,tick,tier,report,elapsed,created
                 FROM jobs WHERE engine=? ORDER BY id DESC LIMIT 30""", (VERSION,))
    for row in rows:
        if row["report"]:
            row["report"] = json.loads(row["report"])
    return rows


@lru_cache(maxsize=8)
def history(w):
    frames = list(replay(w))
    stats = observe(frames)
    a = np.stack(frames)
    if w.kind == "field":
        raw = np.rint(a * 255).astype(np.uint8).tobytes()
    else:
        raw = np.packbits(a, axis=None).tobytes()
    edges = np.argwhere(np.triu(graph(w.seed), 1)).tolist() if w.kind == "graph" else []
    return dict(rule=w.rule, seed=w.seed, kind=w.kind, shape=list(a.shape[1:]),
                size=len(frames), stats=stats, card=research_card(stats), edges=edges,
                frames=base64.b64encode(raw).decode("ascii"))


@app.get("/api/worlds/{key}")
def trace(key: str):
    if key in PRESETS:
        return history(PRESETS[key])
    if key.startswith("job-") and key[4:].isascii() and key[4:].isdigit() and len(key) < 20:
        rows = query("SELECT rule,seed FROM jobs WHERE id=? AND state='done' AND engine=?",
                     (int(key[4:]), VERSION))
        if rows:
            return history(World(**rows[0]))
    raise HTTPException(404, "No completed world with this id")


def ledger_roots():
    more = os.getenv("UNIVERSELAB_LEDGERS", "")
    return [DATA, *[Path(p) for p in more.split(os.pathsep) if p]]


app.include_router(observatory.build(lambda: DATA, ledger_roots))
app.include_router(research_view.build(lambda: DATA, ledger_roots))

dist = ROOT / "web" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="observer")
