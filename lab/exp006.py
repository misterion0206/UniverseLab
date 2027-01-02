"""EXP-006 v1: with equal nodes and edges, does the arrangement of the edges change how often
exact repeats are detected?

python -m lab.exp006 panel|networks|cost|calibrate SHARD
python -m lab.exp006 FOLDER observe|verify|status [PATIENCE_SECONDS]
Importing or printing the panel never evaluates a formal world.
"""
import json
from pathlib import Path
from random import Random
import sys
from time import process_time

import numpy as np

from . import batch, trace, worlds
from .exp004 import rejection, toggled
from .graph import CUTOFF, GraphWorld
from .sampler import draw, unique
from reference import graph_reference as ref

END, RULES, SEEDS = 1024, 512, 4
STARTS = (2026123161, 2026123162, 2026123163)  # Rules, seeds, positions of the detailed checks.
NODES, DEGREE = 256, 8
TOPOLOGIES = {"lattice": (16, 16), "rewired": (16, 16), "random": (NODES,)}
CONTROL_STEPS = 64
PROBE_START, PROBE_RULES = 2026123130, 50
CALIBRATION_START, SHARDS, CALIBRATION_RULES = 2026123160, 6, 160
DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"


def intervals(first):
    return [(a, b) for a in range(first, DEGREE + 1) for b in range(a, DEGREE + 1)]


def population():
    """Births on one unbroken range of counts. Survival on one such range, or never."""
    return [(b, s) for b in intervals(1) for s in [None, *intervals(0)]]


def rule(birth, survive):
    text = ["" if part is None else ",".join(map(str, range(part[0], part[1] + 1)))
            for part in (birth, survive)]
    return f"G:B{text[0]}/S{text[1]}"


def counts(text):
    """Birth and survival counts, parsed without the engine."""
    return [[int(n) for n in part[1:].split(",") if n] for part in text[2:].split("/")]


def used():
    """Rules seen by the probe or the calibration. Neither may enter the panel."""
    size = len(population())
    probe = unique(PROBE_START, size, PROBE_RULES)
    drawn = [i for i in unique(CALIBRATION_START, size, CALIBRATION_RULES + PROBE_RULES)
             if i not in probe]
    return probe, drawn[:CALIBRATION_RULES]


def rows_for(texts, seeds, positions, name):
    """Every world has its own start and, except on the lattice, its own network."""
    out = []
    for r, text in enumerate(texts):
        position = draw(positions, SEEDS)
        for s in range(SEEDS):
            for level in TOPOLOGIES:
                seed, network = next(seeds), next(seeds)
                out.append(dict(key=f"{name}{r+1:03}-S{s+1}-{level}", rule=text, level=level, seed=seed,
                                topology_seed=None if level == "lattice" else network,
                                detailed=s == position))
    return out


def fresh(start, count):
    return (1 + i for i in unique(start, 2**32 - 1, count))


def calibration():
    texts = [rule(*population()[i]) for i in used()[1]]
    seeds = fresh(CALIBRATION_START, 2 * len(texts) * SEEDS * len(TOPOLOGIES))
    return rows_for(texts, seeds, Random(CALIBRATION_START), "C")


def panel():
    out = {i for part in used() for i in part}
    eligible = [rule(*pair) for i, pair in enumerate(population()) if i not in out]
    texts = [eligible[i] for i in unique(STARTS[0], len(eligible), RULES)]
    seeds = fresh(STARTS[1], 2 * RULES * SEEDS * len(TOPOLOGIES))
    return dict(experiment="EXP-006", version=1, starts=list(STARTS), end=END, cutoff=CUTOFF,
                topologies=TOPOLOGIES, eligible=len(eligible),
                cases=rows_for(texts, seeds, Random(STARTS[2]), "R"))


def encode():
    """One line per world, so a change to the panel is visible line by line."""
    head = panel()
    rows = ",\n".join(json.dumps(row, sort_keys=True) for row in head.pop("cases"))
    return f'{json.dumps(head, sort_keys=True)[:-1]}, "cases": [\n{rows}\n]}}\n'.encode("ascii")


def cases():
    payload = (DOCS / "006-panel.json").read_bytes()
    if encode() != payload:
        raise ValueError("Panel cannot be rebuilt")
    return json.loads(payload)["cases"]


def world(row):
    return GraphWorld(row["rule"], row["seed"], row["level"], TOPOLOGIES[row["level"]],
                      row["topology_seed"])


def observe(row, guard):
    return trace.measure(worlds.law(world(row)), guard, END)


def check(row, record, stream):
    trace.check(record, stream, world(row).world_id, END)


def around(row):
    return ref.network(row["level"], TOPOLOGIES[row["level"]], row["topology_seed"])


def replay(start, network, born, survive, end):
    """Reference trajectory. Shares no network, start or transition code with the engine."""
    state = start
    for tick in range(end + 1):
        if tick:
            state = ref.advance(state, network, born, survive, 0)
        yield np.array(state, dtype=np.uint8)


def without(network, pairs):
    out = [set(near) for near in network]
    for a, b in pairs:
        out[a].discard(b)
        out[b].discard(a)
    return out


def wrong_network(row, network):
    """The lattice loses its wrapped edges. The others are built from the next seed."""
    if row["level"] == "lattice":
        side = TOPOLOGIES["lattice"][1]
        return without(network, [(a, b) for a, near in enumerate(network) for b in near
                                 if abs(a // side - b // side) > 1 or abs(a % side - b % side) > 1])
    return around(dict(row, topology_seed=row["topology_seed"] % (2**32 - 1) + 1))


def controls(row, record, stream, guard):
    """First step at which a deliberately wrong replay is rejected. None means not told apart.

    A None is only accepted when the wrong replay really visits the same states.
    """
    born, survive = counts(row["rule"])
    start, network = ref.initial(row["seed"], CUTOFF, NODES, 1), around(row)
    first = next(a for a, near in enumerate(network) if near)
    wrong = dict(
        one_edge_less=(start, without(network, [(first, min(network[first]))]), born, survive),
        other_network=(start, wrong_network(row, network), born, survive),
        birth_at_2=(start, network, toggled(born, 2), survive),  # A common count at the start.
        other_start=(ref.initial(row["seed"] % (2**32 - 1) + 1, CUTOFF, NODES, 1),
                     network, born, survive))
    right = list(replay(start, network, born, survive, CONTROL_STEPS))
    out = {}
    for name, setup in wrong.items():
        states = list(replay(*setup, CONTROL_STEPS))
        rejected = rejection(states, record, stream, guard)
        differs = next((tick for tick, state in enumerate(states)
                        if not np.array_equal(state, right[tick])), None)
        if rejected != differs:
            raise ValueError(f"Control {name} disagrees with the states")
        out[name] = rejected
    return out


def components(network):
    """Number of connected parts. Description only."""
    left, parts = set(range(len(network))), 0
    while left:
        parts, front = parts + 1, [left.pop()]
        while front:
            new = network[front.pop()] & left
            left -= new
            front += new
    return parts


def verify(row, record, stream, guard):
    born, survive = counts(row["rule"])
    network = around(row)
    frames = trace.verify(replay(ref.initial(row["seed"], CUTOFF, NODES, 1), network, born,
                                 survive, END), record, stream, guard)
    if sum(map(len, network)) != NODES * DEGREE:
        raise ValueError("Unexpected number of edges")
    return dict(frames=frames, components=components(network),
                largest_degree=max(map(len, network)),
                controls=controls(row, record, stream, guard) if row["detailed"] else None)


EXPERIMENT = batch.Experiment(
    name="EXP-006", design="docs/experiments/006.md",
    required=("docs/experiments/006-panel.json", "docs/experiments/006-calibration.json",
              "lab/exp006.py", "lab/exp006_analysis.py", "lab/exp004.py", "lab/exp004_analysis.py",
              "lab/batch.py", "lab/tables.py", "lab/trace.py", "lab/worlds.py", "lab/graph.py",
              "lab/field.py", "lab/volume.py", "lab/density.py", "lab/world_spec.py",
              "lab/engine.py", "lab/sampler.py", "lab/verify.py", "lab/__init__.py",
              "reference/graph_reference.py", "reference/volume_reference.py"),
    cases=cases, observe=observe, check=check, verify=verify,
    budget=batch.Budget(cpu_s=3600, wall_s=10800, case_cpu_s=20, case_wall_s=120,
                        storage=384 * batch.MiB))


def networks():
    """Degrees and clustering of every calibration network, for the table in the design."""
    out = {level: dict(networks=0, degrees=[NODES, 0], clustering=0.0, above_8=0) for level in TOPOLOGIES}
    for row in calibration():
        if row["level"] == "lattice" and out["lattice"]["networks"]:
            continue  # There is only one.
        near, found = around(row), out[row["level"]]
        degrees = list(map(len, near))
        closed = sum(len(near[a] & near[b]) for a in range(NODES) for b in near[a])
        found["networks"] += 1
        found["degrees"] = [min(found["degrees"][0], *degrees), max(found["degrees"][1], *degrees)]
        found["clustering"] += closed / sum(d * (d - 1) for d in degrees)
        found["above_8"] += sum(d > DEGREE for d in degrees) / NODES
    for found in out.values():
        for name in ("clustering", "above_8"):
            found[name] = round(found[name] / found["networks"], 4)
    return out


def cost(rules=8):
    """CPU seconds of one verification without controls, which calibrate does not time."""
    spent, rows = 0.0, [r for r in calibration() if int(r["key"][1:4]) <= rules and not r["detailed"]]
    for row in rows:
        record, stream = observe(row, lambda: None)
        begin = process_time()
        verify(row, record, stream, lambda: None)
        spent += process_time() - begin
    return dict(worlds=len(rows), mean_cpu_s=round(spent / len(rows), 4))


def calibrate(shard):
    """Excluded rules, for cost and sample size only. Shards can run side by side."""
    out = []
    for i, row in enumerate(calibration()):
        if i // len(TOPOLOGIES) % SHARDS != shard:
            continue
        begin = process_time()
        record, stream = observe(row, lambda: None)
        line = dict(row, cycle=record["cycle"], final_on=record["final_on"],
                    observe_cpu_s=process_time() - begin)
        if row["detailed"] and int(row["key"][1:4]) <= 40:
            begin = process_time()
            line.update(report=verify(row, record, stream, lambda: None),
                        verify_cpu_s=process_time() - begin)
        out.append(line)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["panel"]:
        sys.stdout.buffer.write(encode())
    elif sys.argv[1:] in (["networks"], ["cost"]):
        batch.lower_priority()
        print(json.dumps(dict(networks=networks, cost=cost)[sys.argv[1]]()))
    elif sys.argv[1:2] == ["calibrate"]:
        batch.lower_priority()
        print(json.dumps(calibrate(int(sys.argv[2])), indent=1))
    else:
        batch.main(EXPERIMENT, sys.argv[1:])
