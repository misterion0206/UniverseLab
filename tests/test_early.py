import csv
import io
import unittest

import numpy as np

from lab import early, early_data, exp004, network, panels
from lab.volume import step, table

RULE = "3D:B5,6/S4,5,6"


class WhatAPredictorMaySeeTests(unittest.TestCase):
    def test_nothing_after_the_cut_changes_a_feature(self):
        row = dict(rule=RULE, seed=7, level="small")
        states = list(early.start(row))
        for _ in range(30):
            states.append(step(states[-1], table(RULE)))
        seen = early.features(RULE, np.stack(states))
        changed = np.stack(states)
        changed[early.CUT + 1:] ^= 1
        self.assertEqual(seen.tobytes(), early.features(RULE, changed).tobytes())
        changed[early.CUT] ^= 1                                # The last visible step does count.
        self.assertNotEqual(seen.tobytes(), early.features(RULE, changed).tobytes())
        with self.assertRaises(ValueError):
            early.features(RULE, changed[:early.CUT])

    def test_parts_follow_the_panels_and_share_no_family(self):
        rules = {c["rule"] for c in exp004.cases()}
        sides = {}
        for rule in rules:
            side = early.part(rule)
            self.assertEqual(side in ("train", "develop"), panels.side(rule) == "open")
            sides.setdefault(side, set()).add(panels.family(rule))
        self.assertGreater(len(sides["train"]), 100)
        self.assertFalse(sides["train"] & sides["develop"])

    def test_sealed_panels_are_refused(self):
        for name in panels.sealed():
            with self.assertRaises(PermissionError):
                early.examples(name)
            with self.assertRaises(PermissionError):
                early_data.make(name, 0, 1, io.StringIO())

    def test_new_worlds_come_from_unseen_rules_of_their_side(self):
        drawn = early_data.cases("open", 5)
        self.assertEqual(drawn, early_data.cases("open", 5))
        self.assertEqual(panels.unseen({c["rule"] for c in drawn}, "open").__len__(), 5)
        out = io.StringIO()
        told = early_data.make("open", 2, 10, out)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(told["worlds"], 24)
        self.assertEqual(len(rows) + told["repeated_by_cut"], 24)
        self.assertTrue(rows)
        for row in rows:                       # Two implementations give the same answer.
            self.assertEqual(early_data.again(row), [row[c] for c in early_data.ANSWER])


class LearnerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.x = rng.normal(size=(300, early.features(RULE, np.zeros((17, 4, 4, 4))).size))
        self.y = (self.x[:, 0] * self.x[:, 1] > 0).astype(float)         # No single column tells.

    def test_gradient_agrees_with_small_differences(self):
        w = network.begin(self.x.shape[1], 3, 0)
        exact = network.gradient(w, self.x, self.y, .01)
        for i, v in enumerate(w):
            for at in [0, v.size - 1]:
                up, down = [u.copy() for u in w], [u.copy() for u in w]
                up[i].flat[at] += 1e-5
                down[i].flat[at] -= 1e-5
                rough = (network.objective(up, self.x, self.y, .01)
                         - network.objective(down, self.x, self.y, .01)) / 2e-5
                self.assertAlmostEqual(float(exact[i].flat[at]), rough, places=7)

    def test_same_seed_same_weights_and_it_learns_what_a_line_cannot(self):
        x = self.x[:, :4]
        a, b = (network.train(x, self.y, 16, .0001, 5, epochs=400, size=64, rate=.01) for _ in range(2))
        self.assertEqual(a.sha256, b.sha256)
        self.assertNotEqual(a.sha256, network.train(x, self.y, 16, .0001, 6, epochs=1).sha256)
        self.assertLess(early.loss(a(x), self.y), .2)
        self.assertGreater(early.loss(early.logistic(x, self.y)(x), self.y), .6)

    def test_opponents_give_probabilities_and_beat_the_base_rate_when_they_can(self):
        y = (self.x[:, 0] > 0).astype(float)
        plain = early.loss(early.base_rate(self.x, y)(self.x), y)
        for name in ("logistic", "nearest", "trees"):
            fit, choices = early.OPPONENTS[name]
            p = (fit(self.x, y, (5, 3, .1)) if name == "trees" else fit(self.x, y, choices[0]))(self.x)
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            self.assertLess(early.loss(p, y), plain)

    def test_ranking_and_calibration_numbers(self):
        y, p = np.array([0., 0, 1, 1]), np.array([.1, .2, .2, .9])
        self.assertAlmostEqual(early.score(p, y)["ranked"], 3.5 / 4)
        self.assertEqual(early.calibration(p, y, 2), [(2, .15000000000000002, 0.0), (2, .55, 1.0)])


if __name__ == "__main__":
    unittest.main()
