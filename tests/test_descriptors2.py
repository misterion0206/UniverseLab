import unittest

import numpy as np

from lab import descriptor_controls2 as C, descriptors2 as D

SHAPE = (64, 64)


def make(name, seed=3):
    return C.CONTROLS[name][2](np.random.default_rng(seed), SHAPE)


class DescriptorTests(unittest.TestCase):
    def test_surrogates_keep_every_total_and_break_the_rest(self):
        a = make("life")
        for s in D.surrogates(a, np.random.default_rng(1), 3):
            np.testing.assert_array_equal(s.sum(0), a.sum(0))
            np.testing.assert_array_equal(s.sum((1, 2)), a.sum((1, 2)))
            self.assertLess(D.gain(s), D.gain(a) - .3)

    def test_what_the_first_version_got_wrong(self):
        for name in ("density by place", "clumps, density by time", "tiles off the grid, slow", "stretched cells, slow",
                     "one cell walking", "noise, one repeat"):
            with self.subTest(name):
                self.assertIn(D.describe(make(name))["label"], C.CONTROLS[name][1])

    def test_structure_is_still_seen(self):
        for name in ("life", "life, 5 % flips"):
            self.assertEqual(D.describe(make(name))["label"], "structured", name)

    def test_numbers_do_not_change_when_the_torus_is_shifted(self):
        a = make("life")
        one, two = D.describe(a), D.describe(np.roll(a, (5, 3), (1, 2)))
        for n in D.NUMBERS:
            self.assertAlmostEqual(one[n], two[n], places=12, msg=n)
        self.assertLess(D.distance(one, two, dict.fromkeys(D.NUMBERS, 1.0)), 1e-9)

    def test_a_single_return_settles_only_a_deterministic_record(self):
        a = np.stack([C.soup(np.random.default_rng(t), SHAPE) for t in range(40)])
        a[-1] = a[7]
        self.assertEqual(D.describe(a, certain=True)["label"], "periodic")
        self.assertNotIn(D.describe(a)["label"], C.FINDS)

    def test_small_short_or_drawn_input_is_refused(self):
        a = make("life")
        for bad in (a[:, :48], a[:20], a * 255, a.astype(float), np.zeros((40, 0, 64), np.uint8)):
            with self.assertRaises(ValueError):
                D.describe(bad)

    def test_one_false_find_or_one_miss_fails_the_trial(self):
        entry = {"n": ("never", {"noise"}, None), "x": ("exact", {"static"}, None), "s": ("seen", {"structured"}, None)}
        good = {"n | 1x1": {"noise": 9, "unknown": 1}, "x | 1x1": {"static": 10}, "s | 1x1": {"structured": 9, "unknown": 1}}
        self.assertEqual(C.judge(good, entry), [])
        for key, labels in (("n | 1x1", {"noise": 9, "structured": 1}), ("x | 1x1", {"static": 9, "noise": 1}),
                            ("s | 1x1", {"structured": 8, "unknown": 2})):
            self.assertEqual(len(C.judge(good | {key: labels}, entry)), 1)


if __name__ == "__main__":
    unittest.main()
