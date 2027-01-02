import unittest

import numpy as np

from lab import descriptor_controls as C, transfer as T


def glider(steps=40):
    return C.evolve(C.put(np.zeros((48, 48), np.uint8), C.GLIDER, 30, 40), steps)


def noise(seed=1, steps=40, density=.28):
    rng = np.random.default_rng(seed)
    return np.stack([C.soup(rng, (48, 48), density) for _ in range(steps)])


class TrackTests(unittest.TestCase):
    def test_a_glider_is_one_piece_that_crosses_the_edge(self):
        found = T.track(glider())
        self.assertEqual(len(found["pieces"]), 1)
        self.assertEqual(found["pieces"][0], dict(start=0, end=40, steps=40, sizes=(5, 5), moved=(10.0, 10.0)))
        self.assertEqual((found["split"], found["merged"]), (0, 0))

    def test_noise_leaves_no_lasting_piece(self):
        self.assertLess(T.track(noise(density=.03))["pieces"][0]["steps"], 15)

    def test_two_pieces_that_meet_do_not_become_one_long_life(self):
        a = np.zeros((20, 20, 20), np.uint8)
        for t in range(20):
            a[t, 5, min(t, 9)] = a[t, 5, max(19 - t, 10)] = 1
        found = T.track(a[:, :, :])
        self.assertGreaterEqual(found["merged"], 1)
        self.assertLess(max(p["steps"] for p in found["pieces"]), 19)

    def test_wrapped_piece_is_counted_once(self):
        state = np.zeros((9, 9), np.uint8)
        state[0, 0] = state[8, 8] = state[0, 8] = state[8, 0] = 1
        self.assertEqual(T.pieces(state)[1], 1)


class InfluenceTests(unittest.TestCase):
    def test_a_glider_carries_information_forward_at_its_own_pace(self):
        a = glider(60)
        forward, back = T.influence(a, (1, 1), 4), T.influence(a, (-1, -1), 4)
        self.assertEqual(forward["p"], .01)
        self.assertGreater(forward["excess"], 20 * abs(back["excess"]))
        best = max(((T.influence(a, (d, d), 8)["excess"], d) for d in range(-3, 4) if d))
        self.assertEqual(best[1], 2)

    def test_one_step_alone_points_the_wrong_way(self):
        """Kept as a warning. The leading edge changes first, so a short lag must not be read as direction."""
        a = glider(60)
        self.assertGreater(T.influence(a, (-1, -1), 1)["excess"], T.influence(a, (1, 1), 1)["excess"])

    def test_noise_and_scrambled_time_carry_nothing(self):
        for seed in range(3):
            self.assertLess(abs(T.influence(noise(seed), (1, 1))["excess"]), 1e-3)
        a = C.CONTROLS["glider fleet"][1](np.random.default_rng(1), (48, 48))
        mixed = a[np.random.default_rng(2).permutation(len(a))]
        self.assertLess(abs(T.influence(mixed, (1, 1), 4)["excess"]), .2 * T.influence(a, (1, 1), 4)["excess"])

    def test_a_common_driver_is_removed_only_when_it_is_seen_clearly(self):
        rng = np.random.default_rng(5)
        z = (rng.random((200, 40, 40)) < .5).astype(np.uint8)
        x, y = z[1:-1], z[:-2]                        # x follows z after one step, y after two.
        target, own, source, driver = y[2:], y[1:-1], x[1:-1], z[2:-2]
        self.assertGreater(T.information(target, source, own), .9)          # Looks like influence. It is not.
        self.assertLess(abs(T.information(target, source, own, driver)), 1e-3)
        blurred = np.where(rng.random(driver.shape) < .1, 1 - driver, driver)
        self.assertGreater(T.information(target, source, own, blurred), .1)  # A noisy view hides only part of it.

    def test_too_short_records_are_refused(self):
        for lag, steps in ((1, 10), (20, 30), (0, 40)):
            with self.assertRaises(ValueError):
                T.influence(noise(steps=steps), (1, 1), lag)


if __name__ == "__main__":
    unittest.main()
