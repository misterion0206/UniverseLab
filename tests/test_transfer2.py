import unittest

import numpy as np

from lab import transfer as first, transfer2 as T
from lab.descriptor_controls import GLIDER, evolve, put


class InfluenceTests(unittest.TestCase):
    def test_density_that_changes_for_all_cells_is_not_influence(self):
        rng = np.random.default_rng(3)
        a = np.stack([rng.random((24, 24)) < (.15, .45)[t // 12 % 2] for t in range(T.STEPS + 1)]).astype(np.uint8)
        self.assertEqual(first.influence(a, (1, 1))["p"], .01)   # What the first version said.
        found = T.influence(a, (1, 1))
        self.assertGreater(found["p"], .01)
        self.assertLess(abs(found["excess"]), 1e-3)

    def test_a_glider_still_carries_information_forward(self):
        a = evolve(put(np.zeros((32, 32), np.uint8), GLIDER, 3, 4), T.STEPS + 4)
        forward, back = T.influence(a, (1, 1), 4), T.influence(a, (-1, -1), 4)
        self.assertEqual(forward["p"], .01)
        self.assertGreater(forward["excess"], 10 * abs(back["excess"]))

    def test_short_records_are_refused_because_p_would_be_too_coarse(self):
        with self.assertRaises(ValueError):
            T.influence(np.zeros((60, 24, 24), np.uint8), (1, 1))


if __name__ == "__main__":
    unittest.main()
