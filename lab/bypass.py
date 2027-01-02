"""A local language model may suggest the next new world. It can do nothing else.

python -m lab.bypass FOLDER round [MODEL]   one proposal, one new world, one check, one record
python -m lab.bypass FOLDER report          every round from proposal to result, without a model

The model sees finished results and answers with one rule. The host draws the seed, schedules the
world and checks it with a separate program. Whatever goes wrong with the model, the round goes on
with a random rule and keeps the reason. Such a round shows resilience, never model ability.
Registered experiments use other folders and are not reachable from here.
"""
from contextlib import closing
from hashlib import sha256
import http.client
import json
from pathlib import Path
import random
import re
import sqlite3
import sys
from time import monotonic

import numpy as np

from . import archive_reader, batch, checkpoints, engine, plans, research, scheduler, selection
from . import trace, worlds, writer
from reference import universe_pilot

HOST, PORT = "127.0.0.1", 11434  # Ollama on this computer. Never another address.
PATIENCE, REPLY = 60, 64 * 1024  # Seconds for a whole answer, and its largest size in bytes.
END, SEEN = 1024, 12
RULE = re.compile(r"B[1-8]+/S[0-8]*")
REASONS = dict(no_model="沒有指定模型", not_local="不是本機模型", offline="模型服務沒有回應",
               missing_model="服務裡沒有這個模型", timeout="逾時", bad_format="格式不符",
               unreasonable="提案不合理或夾帶其他要求", duplicate="提過的規則")


class Refused(Exception):
    """The model path failed for a named reason."""
    def __init__(self, reason, reply=""):
        super().__init__(reason)
        self.reason, self.reply = reason, reply


# ---- the model, treated as an untrusted stranger ----

def call(method, path, body, deadline, port):
    """One local request with one deadline for everything, so a slow drip cannot hold the round."""
    left = lambda: max(0.01, deadline - monotonic())
    link = http.client.HTTPConnection(HOST, port, timeout=left())
    try:
        link.request(method, path, body and json.dumps(body).encode(), {"Content-Type": "application/json"})
        answer, out = link.getresponse(), b""
        while True:
            if monotonic() > deadline:
                raise Refused("timeout")
            link.sock and link.sock.settimeout(left())
            part = answer.read1(4096)
            if not part:
                break
            out += part
            if len(out) > REPLY:
                raise Refused("bad_format", out[:1000].decode(errors="replace"))
        if answer.status != 200:
            raise Refused("missing_model" if answer.status == 404 else "offline")
        return json.loads(out)
    except TimeoutError as error:
        raise Refused("timeout") from error
    except (OSError, http.client.HTTPException) as error:
        raise Refused("offline") from error
    except (ValueError, RecursionError) as error:
        raise Refused("bad_format", out[:1000].decode(errors="replace")) from error
    finally:
        link.close()


def identity(model, deadline, port):
    """The digest of the installed weights. A name alone does not say which model answered."""
    if not model:
        raise Refused("no_model")
    if model.endswith((":cloud", "-cloud")):
        raise Refused("not_local")
    found = call("GET", "/api/tags", None, deadline, port)
    listed = found.get("models") if isinstance(found, dict) else None
    for item in listed if isinstance(listed, list) else ():
        if isinstance(item, dict) and model in (item.get("name"), str(item.get("name")).removesuffix(":latest")):
            if item.get("remote_host") or item.get("remote_model"):
                raise Refused("not_local")
            return str(item.get("digest", ""))
    raise Refused("missing_model")


def question(seen):
    """Finished results only. No seed, no path, no open experiment."""
    lines = [f"{r['rule']}: " + (f"repeats exactly from step {r['first_repeat']}, period {r['period']}"
                                 if r["first_repeat"] else f"no exact repeat within {END} steps")
             for r in seen] or ["none yet"]
    return ("Worlds are 72 x 128 binary grids with wrapped edges and 8 neighbours. A rule Bx/Sy lists the "
            "neighbour counts that turn a cell on (B, digits 1-8) or keep it on (S, digits 0-8).\n"
            f"Finished observations:\n" + "\n".join(lines) +
            "\nSuggest one rule that is not listed and is likely to teach something new about when exact "
            'repeats appear. Reply with JSON only: {"rule": "Bx/Sy", "reason": "one short sentence"}')


def read_reply(text, known):
    """A rule and a reason, or a refusal. Nothing else in the reply is ever used."""
    try:
        data = json.loads(text)
    except (ValueError, RecursionError, TypeError) as error:
        raise Refused("bad_format", str(text)[:1000]) from error
    if type(data) is not dict or "rule" not in data:
        raise Refused("bad_format", text[:1000])
    rule, reason = data["rule"], data.get("reason", "")
    if set(data) - {"rule", "reason"} or type(rule) is not str or type(reason) is not str:
        raise Refused("unreasonable", text[:1000])
    try:
        if not RULE.fullmatch(rule):
            raise ValueError
        scheduler.validate({"rule": rule})
    except ValueError as error:
        raise Refused("unreasonable", text[:1000]) from error
    if rule in known:
        raise Refused("duplicate", text[:1000])
    return rule, reason[:300]


def ask(model, seen, known, *, patience=PATIENCE, port=PORT):
    deadline = monotonic() + patience
    digest = identity(model, deadline, port)
    prompt = question(seen)
    answer = call("POST", "/api/generate", dict(
        model=model, prompt=prompt, stream=False, format="json",
        options=dict(num_predict=200, temperature=0.8)), deadline, port)
    if type(answer) is not dict or type(answer.get("response")) is not str:
        raise Refused("bad_format", str(answer)[:1000])
    rule, reason = read_reply(answer["response"], known)
    return dict(rule=rule, reason=reason, digest=digest, prompt=prompt, reply=answer["response"][:4000])


# ---- one round ----

def connect(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "runs.db")
    checkpoints.initialize(db)
    selection.initialize(db)
    archive_reader.initialize(db)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS rounds(
        candidate TEXT PRIMARY KEY NOT NULL REFERENCES candidates(id), source TEXT NOT NULL,
        model TEXT, digest TEXT, refusal TEXT, prompt TEXT, reply TEXT,
        created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS results(
        candidate TEXT PRIMARY KEY NOT NULL REFERENCES rounds(candidate), world TEXT NOT NULL,
        record TEXT NOT NULL, frames INTEGER NOT NULL);
    """)
    for table in ("rounds", "results"):
        for op in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS keep_{table}_{op}
                BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'Historical record'); END""")
    return db


def finished(db, limit=-1):
    out = []
    for proposal, record in db.execute("""SELECT c.proposal,r.record FROM results r JOIN candidates c
            ON c.id=r.candidate ORDER BY r.rowid DESC LIMIT ?""", (limit,)):
        cycle = json.loads(record)["cycle"] or {}
        out.append(dict(rule=json.loads(proposal)["rule"], first_repeat=cycle.get("first_repeat"),
                        period=cycle.get("period")))
    return out[::-1]


def suggest(db, model, rng=None, **more):
    """Ask once. On any failure the same round continues with a random rule."""
    known = {json.loads(p)["rule"] for p, in db.execute("SELECT proposal FROM candidates")}
    try:
        return dict(ask(model, finished(db, SEEN), known, **more), source="local-model", refusal=None)
    except Refused as refusal:
        rule, _ = research.propose(rng=rng)
        while rule in known:
            rule, _ = research.propose(rng=rng)
        return dict(rule=rule, reason="隨機抽樣", digest=None, prompt=None, reply=refusal.reply,
                    source="statistical", refusal=refusal.reason)


def expected(world, end):
    """The same world from the pilot program, which shares no transition code with the engine."""
    lut, state = universe_pilot.lookup(world.rule), universe_pilot.initial(world.seed)
    yield state
    for _ in range(end):
        state = universe_pilot.advance(state, lut)
        yield state


def wait_or_stop(folder):
    if (Path(folder) / "pause").exists():
        raise batch.Stopped("Paused")
    busy = batch.pressure(folder)
    if busy:
        raise batch.Stopped(f"Yielded to {busy}")


def begin(db, model, **more):
    """Proposal, decision and birth of one new world."""
    found = suggest(db, model, **more)
    key = f"R2-{db.execute('SELECT count(*) FROM rounds').fetchone()[0] + 1:04}"
    with db:
        selection.propose(db, key, experiment="R2-bypass", hypothesis=found["reason"] or "未說明",
                          source=found["source"], proposal={"rule": found["rule"]}, cost_cpu_ms=0)
        selection.choose(db, key, "initial", policy="bypass", visible_tick=0, features={},
                         probability=None, action="select", reason=found["refusal"] or "model proposal")
        db.execute("INSERT INTO rounds(candidate,source,model,digest,refusal,prompt,reply)"
                   " VALUES(?,?,?,?,?,?,?)", (key, found["source"], model, found["digest"],
                                              found["refusal"], found["prompt"], found["reply"]))
    scheduler.schedule(db, [key], plans.ObservationPlan(END))
    return key


def unfinished(db):
    row = db.execute("""SELECT candidate FROM rounds WHERE candidate NOT IN
                        (SELECT candidate FROM results) ORDER BY candidate LIMIT 1""").fetchone()
    return row and row[0]


def complete(db, folder, key):
    """Run to the end, then replay with the other program. Can be stopped and resumed anywhere."""
    if not db.execute("SELECT 1 FROM observations WHERE job=?", (key,)).fetchone():
        scheduler.schedule(db, [key], plans.ObservationPlan(END))  # Stopped between choice and birth.
    guard = lambda: wait_or_stop(folder)
    run, (world, plan) = plans.latest(db, key), plans.read_plan(db, key)
    with writer.hold(db) as lease:
        while run.tick < plan.end:
            guard()
            run = checkpoints.commit_chunk(db, run, lease=lease)
    law = worlds.law(world)
    record, stream = trace.measure(law, guard, plan.end)
    if sha256(checkpoints.recover(db, key).state).digest() != stream[-32:]:
        raise ValueError("Saved run and measurement differ")
    frames = trace.verify(expected(world, plan.end), record, stream, guard, law.active)
    with db:
        selection.observed(db, key, world.world_id)
        db.execute("INSERT INTO results VALUES(?,?,?,?)", (key, world.world_id, json.dumps(record), frames))
    return record


def one_round(folder, model=None, **more):
    batch.lower_priority()
    with closing(connect(folder)) as db:
        wait_or_stop(folder)
        key = unfinished(db) or begin(db, model, **more)
        complete(db, folder, key)
        return key


# ---- report without a model ----

def report(db):
    rows = db.execute("""SELECT r.candidate,r.source,r.model,r.digest,r.refusal,c.proposal,c.hypothesis,
        s.world,s.record,s.frames FROM rounds r JOIN candidates c ON c.id=r.candidate
        LEFT JOIN results s ON s.candidate=r.candidate ORDER BY r.candidate""").fetchall()
    real = [r for r in rows if r[1] == "local-model" and r[7]]
    out = ["# 本機模型旁路提案", "", "由紀錄產生，沒有使用模型撰寫。", "",
           f"共 {len(rows)} 輪，其中 {len(real)} 輪由本機模型提案並完成查證。" + (
               "" if real else "**沒有任何一輪由真實模型完成。其餘各輪只證明失效時研究不會停，模型仍是未驗。**"), ""]
    for key, source, model, digest, refusal, proposal, why, world, record, frames in rows:
        who = (f"本機模型 {model}（權重 {digest[:12] or '沒有指紋'}）" if source == "local-model"
               else f"隨機抽樣，因為{REASONS[refusal]}" + (f"（{model}）" if model else ""))
        out += [f"## {key}　{json.loads(proposal)['rule']}", "", f"- 提案：{who}", f"- 提案理由：{why}"]
        if world is None:
            out.append("- 結果：尚未完成，不是陰性結果")
        else:
            cycle = json.loads(record)["cycle"]
            out += [f"- 世界：{world}", "- 結果：" + (
                f"第 {cycle['first_repeat']} 步首次精確重複，週期 {cycle['period']}" if cycle
                else f"{END} 步內沒有精確重複"), f"- 查證：另一份程式逐步重演 {frames} 個狀態，全部相符"]
        out.append("")
    return "\n".join(out)


def main(args):
    sys.stdout.reconfigure(encoding="utf-8")
    if len(args) in (2, 3) and args[1] == "round":
        print("完成", one_round(args[0], args[2] if len(args) == 3 else None))
    elif len(args) == 2 and args[1] == "report":
        with closing(connect(args[0])) as db:
            print(report(db))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
