import json
from pathlib import Path
import unittest

import numpy as np

from lab import world_controls as C, world_measure as M
from lab.density import DensityWorld
from lab.graph import GraphWorld
from lab.world_spec import WorldSpec


class WorldOnlyTests(unittest.TestCase):
    def test_pictures_and_other_worlds_cannot_enter(self):
        picture = np.zeros((65, 72, 128), np.uint8)
        for thing in (picture, "B3/S23", [picture]):
            with self.assertRaises(TypeError):
                M.record(thing)
            with self.assertRaises(TypeError):
                M.describe(thing)
        with self.assertRaises(TypeError):
            M.record(object.__new__(GraphWorld))

    def test_the_record_is_the_world_from_its_start_step(self):
        kept = M.record(WorldSpec("B3/S23", 5), start=3, steps=45)
        states = WorldSpec("B3/S23", 5)
        from lab import worlds
        every = list(worlds.replay(worlds.law(states), 48))
        np.testing.assert_array_equal(kept.states, np.stack(every[3:]))
        self.assertEqual(kept.world_id, states.world_id)

    def test_life_has_structure_and_its_scrambled_copy_has_not(self):
        kept = M.record(WorldSpec("B3/S23", 11))
        mixed = M.scrambled(kept, 1)
        np.testing.assert_array_equal(kept.states.sum((1, 2)), mixed.states.sum((1, 2)))
        self.assertEqual(M.describe(kept)["label"], "structured")
        self.assertNotEqual(M.describe(mixed)["label"], "structured")

    def test_repeats_are_facts_whatever_the_picture(self):
        kept = M.record(WorldSpec("B7/S012347", 1))
        self.assertEqual((M.describe(kept)["label"], M.describe(M.scrambled(kept, 2))["label"]), ("static", "static"))
        self.assertEqual(M.describe(M.record(DensityWorld("B7/S012347", 1)))["label"], "static")

    def test_drawn_rules_are_fixed_and_distinct(self):
        rules = C.drawn(100)
        self.assertEqual(len(set(rules)), 100)
        self.assertEqual(rules[:10], C.drawn(10))


if __name__ == "__main__":
    unittest.main()
