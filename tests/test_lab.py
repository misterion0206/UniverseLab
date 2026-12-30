import itertools
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import httpx
import asyncio

from lab import api, store, research
from lab.engine import (World, VOLUME, GRAPH, FIELD, replay, stepper, graph,
                        graph_step, initial, field_step)
from lab.verify import verify


def test_reference():
    assert verify() == []


@pytest.mark.parametrize("rule", ["B0/S", "foo", "B33/S2", "B8/S21", "B3/S;exit"])
def test_rule_validation(rule):
    with pytest.raises(ValueError):
        World(rule, 1)


@pytest.mark.parametrize("key,count", [("orbit", 0), ("control", 2373)])
def test_compare(key, count):
    frames = list(replay(api.PRESETS[key], 46))
    assert np.count_nonzero(frames[16] != frames[46]) == count


def test_volume_wrap():
    spec = World(VOLUME, 19)
    a = initial(spec)[:5, :5, :5]
    out = stepper(spec)(a)
    for index in np.ndindex(a.shape):
        n = sum(int(a[tuple((np.array(index)+d) % 5)])
                for d in itertools.product([-1, 0, 1], repeat=3) if any(d))
        assert out[index] == (n == 5 or (n == 4 and a[index]))


def test_fixed_graph_permutation():
    adj = graph(7)
    x = initial(World(GRAPH, 7))
    p = np.random.default_rng(7).permutation(96)
    assert np.array_equal(graph_step(x, adj)[p], graph_step(x[p], adj[p][:, p]))


def test_field():
    a = initial(World(FIELD, 1))
    assert np.array_equal(field_step(a), stepper(World(FIELD, 1))(a))
    assert all(x.dtype == np.float64 and x.min() >= 0 and x.max() <= 1
               for x in replay(World(FIELD, 1), 24))


@pytest.mark.parametrize("corrupt", [False, True])
def test_recovery_readonly(tmp_path, monkeypatch, corrupt):
    monkeypatch.setattr(api, "DATA", tmp_path)
    db = store.connect(tmp_path)
    store.enqueue(db, "B258/S01234567", "fixture", seed=33)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE jobs SET seed=22")
    db.rollback()
    store.chunk(db, tmp_path)
    db.close()
    if corrupt:
        (tmp_path / "1-32.bin").write_bytes(b"broken")
    db = store.connect(tmp_path)
    async def exercise():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            assert (await client.post("/api/worlds/orbit", json={"seed": 99})).status_code == 405
            assert (await client.get("/api/worlds/orbit")).json()["stats"]["period"] == 30
            assert (await client.get("/api/worlds/job-1")).status_code == 404
            assert (await client.get("/api/jobs")).json()[0]["tick"] == 32
            for _ in range(7):
                assert store.chunk(db, tmp_path)
            assert not store.chunk(db, tmp_path)
            assert (await client.get("/api/worlds/job-1")).json()["stats"]["period"] == 30
            assert (await client.get("/api/jobs")).json()[0]["tier"] == "C"
    asyncio.run(exercise())
    db.close()


def test_disk_pressure(monkeypatch, tmp_path):
    monkeypatch.setattr(store.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    assert store.pressure(tmp_path) == "disk"


def test_proposals(monkeypatch):
    import io

    def answer(payload):
        return io.BytesIO(json.dumps({"response": json.dumps(payload)}).encode())
    for value, source in [({"rule": "B3/S23"}, "local:test"),
                          ({"rule": "B3/S23", "seed": 2}, "random-fallback"),
                          ({"rule": "unsupported"}, "random-fallback")]:
        monkeypatch.setattr(research.urllib.request, "urlopen", lambda *a, **k: answer(value))
        assert research.propose("test")[1] == source

    def offline(*args, **kwargs):
        raise OSError
    monkeypatch.setattr(research.urllib.request, "urlopen", offline)
    assert research.propose("test")[1] == "random-fallback"
