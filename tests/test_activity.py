from collections import defaultdict, deque
import csv
from hashlib import sha256

import numpy as np
import pytest

from lab.activity import measure
from lab.verify import REFERENCE
from reference import universe_pilot as pilot


def test_missing_and_denominators():
    grid = np.zeros((2, 3), dtype=np.uint8)
    for end in (0, 1, 15, 16):
        last, recent = measure([grid] * end + [1-grid], end=end)
        assert last["value"] == (1 if end else None)
        assert recent["value"] == (1/16 if end == 16 else None)
        assert recent["denominator"] == (96 if end == 16 else None)
        assert bool(recent["missing"]) == (end < 16)
    with pytest.raises(ValueError):
        measure([grid], end=17)


def test_posthoc_panel():
    groups = defaultdict(list)
    with REFERENCE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            groups[row["rule"]].append(row)
    different = crossed = count = 0
    for rule, rows in groups.items():
        table = pilot.lookup(rule)
        state = np.stack([pilot.initial(int(r["seed"])) for r in rows])
        tail = deque([state], maxlen=17)
        for _ in range(256):
            state = pilot.advance(state, table)
            tail.append(state)
        for i, row in enumerate(rows):
            assert sha256(state[i].tobytes()).hexdigest() == row["sha256_t256"]
            last, recent = measure((a[i] for a in tail), end=256)
            assert recent["changed"] == int(row["changes_241_256"])
            assert last["changed"] == int(np.bitwise_xor(tail[-1][i], tail[-2][i]).sum())
            different += last["changed"] * 16 != recent["changed"]
            crossed += ((last["changed"] * 20 >= last["denominator"]) !=
                        (recent["changed"] * 20 >= recent["denominator"]))
            count += 1
    assert (count, different, crossed) == (640, 504, 9)
