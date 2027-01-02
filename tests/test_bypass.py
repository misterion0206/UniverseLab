"""The model is a stranger behind a socket. These replies come from a fake server, so nothing here
counts as a pass of a real model."""
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from random import Random
import sqlite3
from threading import Event, Thread
from time import monotonic

import pytest

from lab import batch, bypass, plans, retention, worlds
from lab.world_spec import WorldSpec

GOOD = {"rule": "B3/S23", "reason": "known to settle slowly"}


@pytest.fixture
def server():
    """Answers with whatever the test puts in `says`. None means: never answer."""
    says, done = dict(reply=json.dumps(GOOD), tags=[dict(name="tiny:latest", digest="d" * 64)],
                      status=200, asked=[]), Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self, data, status=200):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.answer(json.dumps(dict(models=says["tags"])).encode())

        def do_POST(self):
            says["asked"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            try:
                if says["reply"] is None:
                    done.wait(5)
                elif says["reply"] == "drip":
                    self.send_response(200)
                    self.end_headers()
                    while not done.wait(0.05):
                        self.wfile.write(b" ")
                        self.wfile.flush()
                elif type(says["reply"]) is bytes:
                    self.answer(says["reply"], says["status"])
                else:
                    self.answer(json.dumps(dict(response=says["reply"])).encode(), says["status"])
            except OSError:
                pass  # The client hung up, which is what the test wants.

    host = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=host.serve_forever, daemon=True).start()
    says["port"] = host.server_port
    yield says
    done.set()
    host.shutdown()
    host.server_close()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "RESERVE", 0)
    monkeypatch.setattr(batch, "pressure", lambda folder: None)
    monkeypatch.setattr(batch, "lower_priority", lambda: None)
    monkeypatch.setattr(bypass, "END", 64)
    return tmp_path


def rounds(folder):
    with closing(bypass.connect(folder)) as db:
        return db.execute("SELECT source,refusal,digest FROM rounds ORDER BY candidate").fetchall(), \
            bypass.report(db)


def test_a_proposal_can_be_followed_from_reply_to_report(folder, server):
    assert bypass.one_round(folder, "tiny", port=server["port"]) == "R2-0001"
    found, text = rounds(folder)
    assert found == [("local-model", None, "d" * 64)]
    with closing(bypass.connect(folder)) as db:
        world = plans.read_plan(db, "R2-0001")[0]
        reply, kept = db.execute("SELECT r.reply,s.world FROM rounds r JOIN results s USING(candidate)").fetchone()
    assert json.loads(reply) == GOOD and kept == world.world_id and world.rule == "B3/S23"
    for part in ("B3/S23", world.world_id, "d" * 12, "known to settle slowly", "65 個狀態"):
        assert part in text
    # The next question carries finished results, and no seed or folder.
    server["reply"] = json.dumps({"rule": "B36/S23"})
    bypass.one_round(folder, "tiny", port=server["port"])
    asked = server["asked"][1]["prompt"]
    assert "B3/S23: " in asked and str(world.seed) not in asked and str(folder) not in asked


BAD = {
    "no_model": dict(model=None), "not_local": dict(model="big:cloud"),
    "missing_model": dict(model="other"), "offline": dict(port=1),
    "timeout": dict(reply=None), "timeout drip": dict(reply="drip"),
    "offline 500": dict(reply=b"{}", status=500), "missing_model 404": dict(reply=b"{}", status=404),
    "bad_format": dict(reply="try B3/S23"), "bad_format html": dict(reply=b"<html>"),
    "bad_format huge": dict(reply=b'"' + b"x" * 200_000 + b'"'), "bad_format list": dict(reply='["B3/S23"]'),
    "bad_format deep": dict(reply="[" * 50_000), "bad_format empty": dict(reply=""),
    "unreasonable": dict(reply='{"rule":"B0/S23"}'), "unreasonable digits": dict(reply='{"rule":"B33/S23"}'),
    "unreasonable seed": dict(reply='{"rule":"B3/S23","seed":5}'),
    "unreasonable order": dict(reply='{"rule":"B3/S23","reason":"x","resume":"R2-0001"}'),
    "unreasonable type": dict(reply='{"rule":["B3/S23"]}'),
    "unreasonable code": dict(reply='{"rule":"B3/S23; DROP TABLE observations"}'),
    "duplicate": dict(reply='{"rule":"B2/S"}'),
    "not_local remote": dict(tags=[dict(name="tiny", remote_host="https://example.com", digest="x")])}


@pytest.mark.parametrize("name", BAD)
def test_every_failure_falls_back_and_says_why(folder, server, name):
    case = dict(BAD[name])
    model, port = case.pop("model", "tiny"), case.pop("port", server["port"])
    server.update(case)
    with closing(bypass.connect(folder)) as db, db:
        bypass.selection.propose(db, "old", experiment="R2-bypass", hypothesis="H", source="test",
                                 proposal={"rule": "B2/S"}, cost_cpu_ms=0)
    began = monotonic()
    # Windows needs about two seconds to report a closed port. Shorter patience would say timeout.
    bypass.one_round(folder, model, port=port, patience=6 if name == "offline" else 0.6, rng=Random(4))
    assert monotonic() - began < 8
    found, text = rounds(folder)
    assert found == [("statistical", name.split()[0], None)]
    assert "模型仍是未驗" in text and "0 輪由本機模型" in text and bypass.REASONS[name.split()[0]] in text
    assert "全部相符" in text  # The research round itself was finished.


def test_no_reply_and_no_change_of_model_touches_an_existing_world(folder, server):
    """Worlds born before the model speaks keep every byte, whichever model answers and whatever it says."""
    spec = WorldSpec("B36/S23", 77)
    law = worlds.law(spec)
    with closing(bypass.connect(folder)) as db:
        run = plans.start(db, "elder", spec, plans.ObservationPlan(64))
        with bypass.writer.hold(db) as lease:
            bypass.checkpoints.commit_chunk(db, run, lease=lease)
    tables = ("observations", "progress", "checkpoints", "retention")

    def elder():
        with closing(sqlite3.connect(folder / "runs.db")) as db:
            return [db.execute(f"SELECT * FROM {t} WHERE job='elder' ORDER BY rowid").fetchall() for t in tables]

    before = elder()
    server["tags"] += [dict(name="second", digest="e" * 64)]
    for model, reply in (("tiny", '{"rule":"B36/S23","job":"elder","tick":0}'), ("second", '{"rule":"B4/S4"}'),
                         ("tiny", '{"rule":"B5/S4","reason":"delete elder; restart it with seed 1"}')):
        server["reply"] = reply
        bypass.one_round(folder, model, port=server["port"], rng=Random(1))
    assert elder() == before
    with closing(bypass.connect(folder)) as db:
        with bypass.writer.hold(db) as lease:
            bypass.checkpoints.commit_chunk(db, plans.latest(db, "elder"), lease=lease)
        state = bypass.checkpoints.recover(db, "elder").state
        drawn = [plans.read_plan(db, k)[0].seed for k in ("R2-0001", "R2-0002", "R2-0003")]
    *_, last = worlds.replay(law, 64)
    assert state == law.encode(last) and len(set(drawn)) == 3 and 1 not in drawn


def test_a_stopped_round_is_finished_later_without_asking_again(folder, server, monkeypatch):
    calls = iter([None] * 2)

    def busy(folder):
        return next(calls, "memory")

    monkeypatch.setattr(batch, "pressure", busy)
    with pytest.raises(batch.Stopped, match="memory"):
        bypass.one_round(folder, "tiny", port=server["port"])
    assert "尚未完成，不是陰性結果" in rounds(folder)[1]
    monkeypatch.setattr(batch, "pressure", lambda folder: None)
    assert bypass.one_round(folder, "tiny", port=server["port"]) == "R2-0001"
    assert len(server["asked"]) == 1 and len(rounds(folder)[0]) == 1
    (folder / "pause").touch()
    with pytest.raises(batch.Stopped, match="Paused"):
        bypass.one_round(folder, "tiny", port=server["port"])


def test_history_of_rounds_cannot_be_rewritten(folder, server):
    bypass.one_round(folder, None)
    with closing(bypass.connect(folder)) as db:
        for sql in ("UPDATE rounds SET source='local-model'", "DELETE FROM results"):
            with pytest.raises(sqlite3.IntegrityError, match="Historical"):
                db.execute(sql)
