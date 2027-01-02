import json
from pathlib import Path
from random import Random
import subprocess
import tempfile
import unittest

from lab import panels as P

ROOT = Path(__file__).resolve().parents[1]


class SplitTests(unittest.TestCase):
    def test_rules_that_share_a_law_share_a_side(self):
        self.assertEqual(P.family("B3/S23"), P.family("G:B3/S2,3"))
        self.assertEqual(P.family("B3/S23"), P.family("B0123478/S01234678"))      # On and off exchanged.
        self.assertNotEqual(P.family("B3/S23"), P.family("3D:B3/S2,3"))
        self.assertNotEqual(P.family("B3/S23"), P.family("B36/S23"))
        self.assertEqual(P.family((35038, 59589)), P.family((35499, 59999)))
        self.assertEqual(P.family("G:B3,9/S2,3"), "G:3,9/2,3")                 # Nine neighbours exist on graphs only.
        for bad in ("B9/S", "3D:B27/S", "life"):
            with self.assertRaises(ValueError):
                P.family(bad)

    def test_every_family_has_one_side_and_shares_are_as_stated(self):
        rules = [f"B{''.join(str(n) for n in range(1, 9) if b >> n & 1)}/S{''.join(str(n) for n in range(9) if s >> n & 1)}"
                 for b in range(0, 512, 2) for s in range(0, 512, 7)]
        sides = [P.side(r) for r in rules]
        for panel in P.PANELS:
            self.assertAlmostEqual(sides.count(panel) / len(rules), P.SHARE / 100, delta=.012)

    def test_published_rules_are_never_unseen(self):
        for name in ("002", "003", "004", "006"):
            panel = json.loads((ROOT / f"docs/experiments/{name}-panel.json").read_text(encoding="utf-8"))
            rules = {c["rule"] for c in panel.get("cases", panel.get("pairs"))}
            self.assertTrue(all(P.family(r) in P.exposed() for r in rules), name)
            for side in P.PANELS:
                self.assertEqual(P.unseen(rules, side), [])
        self.assertIn(P.family("B7/S012347"), P.exposed())                       # Run by a test only.

    def test_a_selector_cannot_ask_for_a_held_out_rule(self):
        rules = [f"B{n}/S{m}" for n in range(1, 9) for m in range(9)]
        free = [r for r in rules if P.side(r) == "open"]
        held = [r for r in rules if P.side(r) != "open"]
        self.assertEqual(P.for_choice(free), free)
        self.assertTrue(held)
        with self.assertRaises(PermissionError):
            P.for_choice([*free, held[0]])


class OpeningTests(unittest.TestCase):
    def test_a_panel_opens_once_and_only_for_a_committed_design(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "docs/panels").mkdir(parents=True)
            page = "docs/design.md"
            git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                                            cwd=root, check=True, capture_output=True)
            git("init", "-q")
            (root / page).write_text("UL-000 uses P1\n", encoding="utf-8")
            (root / "docs/other.md").write_text("nothing\n", encoding="utf-8")

            def refused(panel="P1", task="UL-000", design=page):
                with self.assertRaises(PermissionError):
                    P.open_panel(panel, task, design, root)
            refused()                                                     # Not committed.
            git("add", "-A"), git("commit", "-qm", "design")
            (root / page).write_text("UL-000 uses P1, changed\n", encoding="utf-8")
            refused()                                                     # Changed since.
            (root / page).write_text("UL-000 uses P1\n", encoding="utf-8")
            refused(panel="P2"), refused(task='say "x"'), refused(design="docs/other.md")
            lock = root / (P.RECORD + ".lock")
            lock.touch()
            refused()                                                     # Someone else is opening.
            lock.unlink()
            P.open_panel("P1", "UL-000", page, root)
            self.assertNotIn("P1", P.sealed(root))
            refused()                                                     # Retired.
            git("add", "-A"), git("commit", "-qm", "opened")
            (root / P.RECORD).unlink()
            self.assertNotIn("P1", P.sealed(root))                        # Deleting the record changes nothing.

    def test_the_record_names_real_committed_designs(self):
        seen = [o["panel"] for o in P.opened()]
        self.assertEqual(len(seen), len(set(seen)))
        for o in P.opened():
            self.assertIn(o["panel"], P.PANELS)
            self.assertTrue((ROOT / o["design"]).is_file())


class AuditTests(unittest.TestCase):
    def test_low_scores_are_drawn_as_often_as_their_stated_chance(self):
        pool = [("big", n) for n in range(40)] + [("small", n) for n in range(4)]
        counts, rng = dict.fromkeys(pool, 0), Random(1)
        for _ in range(4000):
            drawn = P.audit(pool, lambda i: i[0], 8, rng)
            self.assertEqual(len(drawn), 8)
            chance = dict(drawn)
            for item in chance:
                counts[item] += 1
        self.assertEqual({c for (g, _), c in chance.items() if g == "big"}, {4 / 40})   # Not the budget share of 1/2.
        self.assertAlmostEqual(counts["big", 0] / 4000, .1, delta=.02)
        self.assertEqual(counts["small", 3], 4000)

    def test_every_group_gets_a_look_or_the_draw_is_refused(self):
        pool = [(g, n) for g in "abc" for n in range(5)]
        self.assertEqual({i[0] for i, _ in P.audit(pool, lambda i: i[0], 3, Random(2))}, set("abc"))
        with self.assertRaises(ValueError):
            P.audit(pool, lambda i: i[0], 2, Random(2))


if __name__ == "__main__":
    unittest.main()
