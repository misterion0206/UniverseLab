import csv
import json

from lab.calibration import CASES
from lab.sampler import encode, population
from lab.verify import REFERENCE


def test_sampler():
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        original = list(csv.DictReader(stream))
    rules = population()
    assert len(rules) == len(set(rules)) == 130492
    assert set(rules).isdisjoint(row["rule"] for row in original)
    assert set(rules).isdisjoint(rule for rule, seed in CASES)
    first = encode()
    assert first == encode()
    rows = json.loads(first)["cases"]
    assert len({r["case"] for r in rows}) == len(rows) == 256
    assert len({r["rule"] for r in rows}) == 32
    expected = [r["seed"] for r in rows[:8]]
    assert len(set(expected)) == 8 and all(41 <= s < 2**32 for s in expected)
    for rule in {r["rule"] for r in rows}:
        group = [r for r in rows if r["rule"] == rule]
        assert [r["seed"] for r in group] == expected
        assert sum(r["scalar_check"] for r in group) == 1
