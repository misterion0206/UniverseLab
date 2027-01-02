from dataclasses import replace
import random
import unittest

from lab import duplicates as D, observatory
from lab.density import DensityWorld


def worlds(number):
    rows, variants, end = observatory.plan(number)
    return [w for row in rows.values() for _, w in variants(row)], end


class DuplicateTests(unittest.TestCase):
    def top(self, *a):
        found = D.relate(*a)[0]
        return found["relation"], found["experiment"]

    def test_every_registered_experiment_is_found_again_and_only_once(self):
        for n in D.numbers():
            with self.subTest(n):
                mine, end = worlds(n)
                random.Random(1).shuffle(mine)
                found = D.relate(mine, end)
                self.assertEqual([r["experiment"] for r in found if r["relation"] == "same"], [f"EXP-{n}"])
                self.assertEqual(self.top(mine[:5], end), ("same", f"EXP-{n}"))

    def test_one_change_is_never_the_same(self):
        for n in D.numbers():
            mine, end = worlds(n)
            fresh = [replace(w, seed=w.seed % 4294967290 + 1) for w in mine[:40]]
            self.assertEqual(self.top(fresh, end), ("replication", f"EXP-{n}"))
            self.assertEqual(self.top(mine[:40], end * 2), ("longer", f"EXP-{n}"))
            self.assertEqual(self.top(mine[:20] + fresh[:20], end), ("partly done", f"EXP-{n}"))
            self.assertEqual(self.top(fresh, end * 2), ("near", f"EXP-{n}"))
        for n, change in (("003", dict(cutoff=5)), ("004", dict(cutoff=5)), ("004", dict(shape_zyx=(9, 9, 9))),
                          ("005", dict(grain=3)), ("005", dict(substeps=2)), ("006", dict(cutoff=5)),
                          ("006", dict(memory=1))):
            with self.subTest(n=n, change=change):
                mine, end = worlds(n)
                self.assertEqual(self.top([replace(w, **change) for w in mine[:10]], end), ("near", f"EXP-{n}"))

    def test_the_same_world_under_another_class_is_recognised(self):
        mine, end = worlds("002")
        twins = [DensityWorld(w.rule, w.seed, w.initialization.on_if_below) for w in mine[:10]]
        self.assertEqual(self.top(twins, end), ("same", "EXP-002"))
        self.assertEqual(self.top(twins, 1024), ("same", "EXP-002"))

    def test_an_empty_or_unknown_proposal_is_refused(self):
        for a in (([], 10), (worlds("003")[0][:1], 0), ([object()], 10)):
            with self.assertRaises(ValueError):
                D.relate(*a)


if __name__ == "__main__":
    unittest.main()
