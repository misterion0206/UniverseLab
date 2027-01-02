import unittest

import numpy as np

from lab import descriptor_controls as C, descriptors as D


def make(name, seed=3, shape=(48, 48)):
    return C.CONTROLS[name][1](np.random.default_rng(seed), shape)


class DescriptorTests(unittest.TestCase):
    def test_exact_classes_need_no_luck(self):
        for name, label in {"empty": "static", "still blocks": "static", "period 2": "periodic", "period 3": "periodic",
                            "period 30": "periodic", "glider": "moving", "glider fleet": "moving",
                            "shifted soup": "moving"}.items():
            with self.subTest(name):
                self.assertEqual(D.describe(make(name))["label"], label)

    def test_periods_and_shifts_are_exact(self):
        self.assertEqual(D.describe(make("period 30"))["repeat"], (0, 30))
        self.assertEqual(D.describe(make("period 3"))["repeat"][1], 3)
        entry, period, shift = D.describe(make("glider"))["moved"]
        self.assertEqual((period, sorted(map(abs, shift))), (4, [1, 1]))

    def test_a_moved_copy_is_the_same_thing(self):
        a = make("life")
        one, two = D.describe(a), D.describe(np.roll(a, (5, 3), (1, 2)))
        self.assertEqual(one["label"], two["label"])
        for n in ("density", "activity", "entropy", "gain"):   # The others compare with fresh shuffles.
            self.assertAlmostEqual(one[n], two[n], places=12, msg=n)
        self.assertEqual(D.moved(a[0], np.roll(a[0], (5, -3), (0, 1))), (5, -3))

    def test_the_same_density_without_arrangement_is_not_structure(self):
        life, mixed = D.describe(make("life")), D.describe(make("shuffled life"))
        self.assertEqual((life["label"], mixed["label"]), ("structured", "noise"))
        for n in ("arrangement", "clumping", "gain"):
            self.assertGreater(life[n], mixed[n] + (5 if n != "gain" else .5))

    def test_time_order_matters_only_where_it_should(self):
        a = make("slow mixing")
        self.assertGreater(D.gain(a), .2)
        shuffled = np.stack([np.random.default_rng(t).permutation(s.ravel()).reshape(s.shape) for t, s in enumerate(a)])
        self.assertLess(D.gain(shuffled), D.GAIN)

    def test_drawings_and_borders_are_named_before_structure(self):
        for name in ("drawn frame", "enlarged noise", "cut border"):
            self.assertEqual(D.describe(make(name))["label"], "artefact", name)
        self.assertEqual(D.enlarged(np.stack([np.kron(s[:12, :12], np.ones((4, 4), np.uint8)) for s in make("noise")])), 4)

    def test_pictures_and_fields_are_refused(self):
        a = make("life")
        for bad in (a * 255, a.astype(float), a[0], a[:1], np.stack([a] * 3, -1)):
            with self.assertRaises(ValueError):
                D.describe(bad)

    def test_same_input_same_answer_and_the_input_is_untouched(self):
        a = make("life")
        before = a.copy()
        a.flags.writeable = False
        self.assertEqual(D.describe(a, 7), D.describe(a, 7))
        np.testing.assert_array_equal(a, before)

    def test_novelty_is_zero_for_a_known_thing(self):
        one, scale = D.describe(make("life")), dict.fromkeys(D.NUMBERS, 1.0)
        self.assertEqual(D.distance(one, one, scale), 0)
        self.assertGreater(D.distance(one, D.describe(make("noise")), scale), 0)


if __name__ == "__main__":
    unittest.main()
