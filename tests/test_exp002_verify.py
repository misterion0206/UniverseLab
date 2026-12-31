from hashlib import sha256
import unittest

import numpy as np

from lab.exp002_verify import verify, wrong_boundary
from reference import universe_pilot as pilot


class IndependentCheck(unittest.TestCase):
    def test_boundary_and_bad_stream(self):
        a = np.zeros((72, 128), dtype=np.uint8)
        a[0, 0] = a[0, 1] = a[0, -1] = 1
        lut = pilot.lookup("B3/S23")
        self.assertFalse(np.array_equal(wrong_boundary(a, lut), pilot.advance(a, lut)))
        row = dict(rule="B3/S23", seed=1, scalar_check=False)
        with self.assertRaisesRegex(ValueError, "Pilot mismatch at 0"):
            verify(row, {}, bytes(32), lambda: None)

    def test_initial_state_repeat(self):
        row = dict(rule="B/S012345678", seed=1, scalar_check=False)
        digest = sha256(pilot.initial(1).tobytes()).digest()
        record = dict(cycle=dict(entry=0, period=1, first_repeat=1),
                      repeated_short=True, repeated_long=True)
        report = verify(row, record, digest * 4097, lambda: None)
        self.assertEqual(report["frames"], 4097)
        self.assertEqual(report["cycle"], record["cycle"])
