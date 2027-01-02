from pathlib import Path
import tempfile
import unittest

import numpy as np

from lab import early, early_exam as E


class ExamTests(unittest.TestCase):
    """The judge is tried on answers whose truth is known. No real world is used here."""
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(4)
        cls.x = rng.normal(size=(500, 100))
        cls.groups = np.repeat(np.arange(100), 5)
        cls.plain = {n: dict(develop_loss=1, choice=early.OPPONENTS[n][1][0]) for n in E.OPPONENTS}
        cls.plain["trees"]["choice"] = (3, 3, .1)
        cls.plain["logistic"]["develop_loss"] = .5

    def verdict(self, y):
        half = 300
        settings = dict(self.plain, network=dict(choice=(8, .003)))
        return E.examine((self.x[:half], y[:half]), (self.x[half:], y[half:]), self.groups[half:], settings)

    def test_noise_is_never_called_better(self):
        found = self.verdict((np.random.default_rng(5).random(500) < .4).astype(float))
        self.assertEqual(found["verdict"]["rival"], "logistic")
        self.assertLess(found["verdict"]["gap"], 0)      # Less bad than an overfitted rival is not enough.
        self.assertIs(found["verdict"]["better"], None)  # 200 test rows hold fewer than 100 repeats.
        keep, E.FEWEST = E.FEWEST, 10
        try:
            self.assertIs(self.verdict((np.random.default_rng(5).random(500) < .4).astype(float))["verdict"]["better"], False)
        finally:
            E.FEWEST = keep
        self.assertEqual(len(found["network"]["each"]), 5)
        self.assertEqual(len({n["sha256"] for n in found["network"]["each"]}), 5)

    def test_a_column_that_holds_the_answer_is_named(self):
        """Shuffled answers cannot show this. An independent review proved it with this input."""
        y = (self.x[:, 0] > .2).astype(float)
        x = self.x.copy()
        self.assertEqual(E.telling(x[:, 1:], y), [])
        x[:, 60] = y
        self.assertIn(60, E.telling(x, y))

    def test_a_changed_program_stops_the_examination(self):
        with tempfile.TemporaryDirectory() as name:
            page = Path(name) / "page.md"
            page.write_text("0" * 64 + "  lab/early.py\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                E.fixed(page)
            page.write_text("nothing listed\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                E.fixed(page)

    def test_interval_moves_whole_families(self):
        gap = np.r_[np.full(50, -1.), np.full(50, 1.)]
        wide = E.interval(gap, np.r_[np.zeros(50), np.ones(50)])
        self.assertEqual(wide, [-1, 1])                          # Two families carry no certainty.
        self.assertLess(E.interval(np.full(100, -.1), np.arange(100))[1], 0)

    def test_settings_never_see_more_than_they_are_given(self):
        rows = self.x[:80], (self.x[:80, 0] > 0).astype(float)
        keep, E.GRID = E.GRID, [(4, .01)]
        try:
            found = E.choose(rows, rows)
        finally:
            E.GRID = keep
        self.assertEqual(set(found), {*E.OPPONENTS, "network"})
        self.assertEqual(found["network"]["choice"], (4, .01))


if __name__ == "__main__":
    unittest.main()
