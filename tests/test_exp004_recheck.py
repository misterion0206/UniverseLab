from itertools import product
import json

import numpy as np

from reference.exp004_recheck import (CUTOFF, DOCS, SHAPES, analyse, compare, differ, judge, load, pack,
                                      simulate, starts, step, tables, unpack, work)

CASES, ROWS = load()
# One rule whose repeats differ between sizes, at the position with full detail. The whole panel
# runs from the command line.
HITS = {(row["rule"], row["level"], row["key"].split("-")[1]): row["repeated"] for row in ROWS}
PICK = next(case["key"][:7] for case in CASES if case["detailed"] and case["level"] == "small"
            and HITS[case["rule"], "small", case["key"][5:7]] != HITS[case["rule"], "base", case["key"][5:7]])
MINE = [case for case in CASES if case["key"].startswith(PICK)]
PUBLIC = [row for row in ROWS if row["key"].startswith(PICK)]


def test_one_step_matches_a_plain_loop_on_every_shape_and_boundary():
    rng = np.random.default_rng(4)
    laws = [({1, 4, 9, 26}, {0, 8, 13}), ({5, 10, 14, 17}, set())]
    for shape, wrap in product(SHAPES.values(), (True, False)):
        cells = (rng.random((2, *shape)) < .4).astype(np.uint8)
        cells[1, 2:6, 2:6, 2:6] = 1                                  # reaches the highest counts
        w = pack(cells)
        assert np.array_equal(unpack(w), cells)
        got = unpack(step(w, tables(laws, w.dtype), wrap))
        padded = np.pad(cells, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap" if wrap else "constant")
        for i, (born, keep) in enumerate(laws):
            for z, y, x in product(*map(range, shape)):
                on = int(cells[i, z, y, x])
                near = int(padded[i, z:z + 3, y:y + 3, x:x + 3].sum()) - on
                assert got[i, z, y, x] == (near in (keep if on else born))


def test_start_matches_the_written_generator():
    seed = CASES[0]["seed"]
    s, plain = seed, []
    for _ in range(512):
        s = (s ^ (s << 13)) & 0xFFFFFFFF
        s ^= s >> 17
        s = (s ^ (s << 5)) & 0xFFFFFFFF
        plain.append(s < CUTOFF)
    assert starts([seed], (8, 8, 8)).ravel().tolist() == plain


def test_public_rows_rebuild_and_every_fault_is_found():
    own = work(MINE)
    assert len(own) == 3 and compare(MINE, PUBLIC, own) == []
    for column in ("rule", "level", "seed", "stream_sha256", "first_repeat", "entry", "period", "repeated",
                   "initial_on", "final_on", "frames", "open_boundary"):
        changed = [dict(row) for row in PUBLIC]
        changed[1][column] += "1"
        assert [line.split()[1] for line in compare(MINE, changed, own)] == [column]
    assert compare(MINE, PUBLIC[1:], own) and compare(MINE, PUBLIC + PUBLIC[:1], own)
    assert compare(MINE, PUBLIC + [PUBLIC[0] | {"key": "R999-S1-small"}], own)

    def streams(run):
        lines = compare(MINE, PUBLIC, run)
        return {line.split(":")[0] for line in lines if ": stream_sha256 " in line}
    keys = {case["key"] for case in MINE}
    assert streams(simulate(MINE, wrap=False)) == keys               # wrong boundary
    law, keep = MINE[0]["rule"].split("/")
    born = {int(n) for n in law[4:].split(",")} ^ {4}
    wrong = [case | {"rule": f"3D:B{','.join(map(str, sorted(born)))}/{keep}"} for case in MINE]
    assert streams(simulate(wrong)) == keys                          # wrong rule


def test_verdicts_come_from_repeats_and_a_changed_analysis_is_found():
    assert judge([.25] * 39 + [0.] * 249)["verdict"] == "supported"
    assert judge([-.25] * 39 + [0.] * 249)["verdict"] == "contradicted"
    assert judge([.25] * 9 + [-1.] * 1 + [0.] * 278)["verdict"] == "undecided"
    assert judge([0.] * 288, equal=True)["verdict"] == "supported"
    assert judge([.25] * 288, equal=True)["verdict"] == "contradicted"
    assert judge([0.] * 20, equal=True)["verdict"] == "undecided"
    # The public rows stand in for a full run here. The command line uses its own repeats.
    own = {row["key"]: row | {name: int(row[name]) if row[name] else "" for name in
                              ("repeated", "first_repeat", "period", "final_on")} for row in ROWS}
    mine = analyse(CASES, own)
    public = json.loads((DOCS / "004-analysis.json").read_text(encoding="utf-8"))
    assert differ(mine, public) == []
    public["primary"]["positive"] += 1
    public["descriptive"]["end_state"]["base"]["period_2"] -= 1
    del public["descriptive"]["windows"]["256"]
    assert len(differ(mine, public)) == 3
