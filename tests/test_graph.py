"""Graph family: identity, networks, renumbering, hidden layer and the shared storage path."""
from collections import Counter
from contextlib import closing
import json
from random import Random
import sqlite3

import numpy as np
import pytest

from lab import checkpoints as cp, engine, graph, plans, trace, worlds, writer
from lab.graph import GraphWorld
from reference import graph_reference as ref

RULE, BORN, SURVIVE = "G:B2,3/S2,3,5", {2, 3}, {2, 3, 5}
HIDDEN = GraphWorld(RULE, 7, "rewired", (6, 9), 11, 1)
WORLDS = [HIDDEN, GraphWorld(RULE, 7, "lattice", (6, 9)), GraphWorld(RULE, 7, "random", (54,), 11),
          GraphWorld(RULE, 7, "random", (54,), 11, 1)]


def run(world, ticks):
    return list(worlds.replay(worlds.law(world), ticks))


def reference(world, ticks, memory=None):
    around = ref.network(world.topology, world.sizes, world.topology_seed)
    state = ref.initial(world.seed, world.cutoff, *world.shape[::-1])
    out = [state]
    for _ in range(ticks):
        out.append(ref.advance(out[-1], around, BORN, SURVIVE,
                               world.memory if memory is None else memory))
    return out


def neighbours(links, nodes):
    around = [set() for _ in range(nodes)]
    for a, b in links:
        around[a].add(b)
        around[b].add(a)
    return around


def test_identity_is_canonical_and_pinned():
    assert worlds.load(HIDDEN.to_bytes()) == HIDDEN
    assert HIDDEN.world_id == "197b83eaecb28c0e6f6b11a4a89e8a271579b073d3224e21ddfab8d51cc47627"
    assert len({w.world_id for w in WORLDS}) == len(WORLDS)
    changes = (lambda d: d.update(engine="graph-2"), lambda d: d.update(layout=[[0, 0]]),
               lambda d: d.update(memory=2), lambda d: d.update(memory=True),
               lambda d: d.update(hidden=None), lambda d: d.pop("seed"),
               lambda d: d["topology"].update(kind="star"), lambda d: d["topology"].update(seed=None),
               lambda d: d["topology"].update(sizes=[54]), lambda d: d["topology"].update(picks="any"),
               lambda d: d["topology"].update(sizes=[6.0, 9]), lambda d: d.update(topology="lattice"))
    for change in changes:
        document = json.loads(HIDDEN.to_bytes())
        change(document)
        with pytest.raises(ValueError):
            worlds.load(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())


@pytest.mark.parametrize("change", [
    dict(rule="B3/S23"), dict(rule="G:B0/S"), dict(rule="G:B33/S"), dict(rule="G:B3,2/S"),
    dict(topology_seed=3), dict(topology="rewired"), dict(sizes=(3, 9)), dict(sizes=(200, 200)),
    dict(topology="random", topology_seed=3), dict(seed=0), dict(memory=-1)])
def test_invalid_settings_are_refused(change):
    settings = dict(rule=RULE, seed=1, topology="lattice", sizes=(6, 9))
    GraphWorld(**settings)
    with pytest.raises(ValueError):
        GraphWorld(**{**settings, **change})


@pytest.mark.parametrize("world", WORLDS)
def test_network_start_and_steps_match_the_independent_reference(world):
    assert neighbours(world.edges(), world.shape[1]) == ref.network(
        world.topology, world.sizes, world.topology_seed)
    states = run(world, 48)
    assert [s.tolist() for s in states] == reference(world, 48)
    assert len({s.tobytes() for s in states}) > 8  # Not an empty comparison.


def test_networks_differ_only_in_what_they_should():
    lattice, rewired, random = (
        GraphWorld(RULE, 1, "lattice", (16, 16)), GraphWorld(RULE, 1, "rewired", (16, 16), 5),
        GraphWorld(RULE, 1, "random", (256,), 5))
    degrees = {}
    for world in (lattice, rewired, random):
        links = {frozenset(e) for e in world.edges()}
        assert len(links) == len(world.edges()) == 1024 and all(len(e) == 2 for e in links)
        degrees[world.topology] = Counter(map(len, neighbours(links, 256)))
    assert degrees["lattice"] == degrees["rewired"] == {8: 256}
    assert len(degrees["random"]) > 8
    kept = {frozenset(e) for e in lattice.edges()} & {frozenset(e) for e in rewired.edges()}
    assert len(kept) < 100  # Chance alone keeps about 1024 * 8 / 255 = 32.
    assert GraphWorld(RULE, 1, "rewired", (16, 16), 6).edges() != rewired.edges()


def test_lattice_equals_the_frozen_2d_engine():
    old = engine.World(rule="B3/S23", seed=9)
    new = GraphWorld("G:B3/S2,3", 9, "lattice", (engine.H, engine.W))
    state, step = engine.initial(old), engine.stepper(old)
    for mine in run(new, 32):
        assert mine.tobytes() == state.tobytes()
        state = step(state)


@pytest.mark.parametrize("world", WORLDS)
def test_renumbering_and_edge_order_change_nothing(world):
    nodes, rng = world.shape[1], Random(3)
    order = rng.sample(range(nodes), nodes)  # order[old] = new
    links = [(order[a], order[b])[::rng.choice((1, -1))] for a, b in world.edges()]
    rng.shuffle(links)
    step = graph.stepper(links, nodes, world.rule, world.memory)
    states = run(world, 48)
    moved = np.empty_like(states[0])
    moved[:, order] = states[0]
    broken = graph.stepper([*links[1:], (links[0][0], next(
        n for n in range(nodes) if n not in links[0]
        and frozenset((links[0][0], n)) not in map(frozenset, links)))], nodes, world.rule, world.memory)
    other = moved
    for state in states:
        assert np.array_equal(moved[:, order], state)
        moved, other = step(moved), broken(other)
    assert not np.array_equal(moved, other)  # One moved edge is noticed.


def test_hidden_layer_steers_the_world_and_counts_as_state():
    states = run(HIDDEN, 400)
    assert reference(HIDDEN, 48, memory=0)[-1] != states[48].tolist()
    # The law runs backwards: exchange the layers, step, exchange again.
    step = worlds.law(HIDDEN).step
    back = states[-1][::-1]
    for state in states[-2::-1]:
        back = step(back)
        assert np.array_equal(back[::-1], state)
    # Equal visible layers with unequal hidden layers do not form a cycle.
    small = GraphWorld("G:B1/S", 3, "lattice", (4, 4), None, 1)
    record, _ = trace.measure(worlds.law(small), lambda: None, 512)
    seen, visible = {}, None
    for tick, state in enumerate(run(small, 512)):
        if visible is None and state[0].tobytes() in seen:
            visible = tick
        seen.setdefault(state[0].tobytes(), tick)
    assert visible < (record["cycle"] or dict(first_repeat=513))["first_repeat"]


def test_large_degrees_never_match_a_rule():
    star = [(0, n) for n in range(1, 41)]
    everything = "G:B" + ",".join(map(str, range(1, 33))) + "/S" + ",".join(map(str, range(33)))
    state = graph.stepper(star, 41, everything, 0)(np.ones((1, 41), dtype=np.uint8))
    assert state[0, 0] == 0 and state[0, 1:].all()


@pytest.mark.parametrize("world", [HIDDEN, WORLDS[2]])
def test_checkpoint_and_restart_keep_every_layer(world, tmp_path, monkeypatch):
    monkeypatch.setattr(cp.retention, "RESERVE", 0)
    path, whole = tmp_path / "runs.db", [s.tobytes() for s in run(world, 80)]
    with closing(sqlite3.connect(path)) as db:
        cp.initialize(db)
        plans.start(db, "graph", world, plans.ObservationPlan(80))
    for tick in (32, 64, 80):  # A new connection for every chunk, as after a restart.
        with closing(sqlite3.connect(path)) as db:
            cp.initialize(db)
            with writer.hold(db) as lease:
                cp.commit_chunk(db, plans.latest(db, "graph"), lease=lease)
            recovered = cp.recover(db, "graph")
            assert recovered.run.tick == tick and recovered.state == whole[tick]
    law = worlds.law(world)
    with pytest.raises(ValueError):
        law.decode(whole[0][:world.shape[1]] if world.memory else whole[0] + b"\0")
    with pytest.raises(ValueError):
        law.decode(b"\2" * law.size)
