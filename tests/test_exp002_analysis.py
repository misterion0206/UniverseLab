import unittest
from lab.exp002_analysis import analyze, summarize


class AnalysisTest(unittest.TestCase):
    def test_zero(self):
        self.assertIsNone(summarize(["early"])["ratio"])
    def test_missing(self):
        r = summarize(["late", "no_repeat", "long_missing", "short_missing"])
        self.assertEqual((r["N"], r["D"], r["U"]), (1, 2, 1))
        self.assertEqual((r["lower"], r["upper"]), (1/3, 2/3))
    def test_grouping(self):
        p = [dict(case="a", rule="r", seed=1), dict(case="b", rule="r", seed=2)]
        o = [dict(case="a", status="done", repeated_short="False", repeated_long="True", first_repeat="872")]
        v = [dict(case="a", status="done", frames="4097")]
        r = analyze(p, o, v)
        self.assertEqual(r["overall"]["N"], 1)
        self.assertEqual(r["overall"]["short_missing"], 1)
        self.assertEqual(sum(x["N"] for x in r["by_seed"].values()), 1)
        self.assertEqual(r["by_rule"]["r"], r["overall"])
        with self.assertRaises(ValueError):
            analyze(p, o+o, v)
