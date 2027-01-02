import copy
from pathlib import Path
import unittest

from lab import memory as M
from tools import memory_check

ROOT = Path(__file__).resolve().parents[1]


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.memory = memory_check.load(), M.Memory()

    def broken(self, **change):
        data = copy.deepcopy(self.data)
        data["note"][0].update(change)
        return data

    def test_every_note_is_a_quote_of_one_kind(self):
        self.assertEqual(set(memory_check.check(self.data)), set(memory_check.KINDS))
        for change in (dict(text="這句話不在任何來源檔裡面"), dict(kind="guess"), dict(state="maybe"), dict(about="EXP-999"),
                       dict(extra=1)):
            with self.subTest(change), self.assertRaises(ValueError):
                memory_check.check(self.broken(**change))

    def test_sealed_answers_never_enter(self):
        text = self.data["note"][0]["text"]
        for name in ("docs/collaboration/R1-answers-A.json", "docs/collaboration/R1-ANSWERS.md", "docs/blind/key.md",
                     "docs/holdout-7.json", "docs/../data/x.md", "data/exp005/ledger.db"):
            with self.subTest(name), self.assertRaises(ValueError):
                memory_check.check(self.broken(source=name), read=lambda _: text)
            self.assertNotIn(name, {n["source"] for n in self.data["note"]})

    def test_test_questions_never_enter(self):
        sources = {n["source"] for n in self.data["note"]} | {s["source"] for s in self.data["study"]}
        self.assertFalse([s for s in sources if s.startswith("docs/memory/")])

    def test_nothing_recorded_means_unknown(self):
        found = self.memory.look("CAND-DENSITY-4096", "support")
        self.assertTrue(found["unknown"])
        self.assertEqual(found["notes"], [])
        with self.assertRaises(ValueError):
            self.memory.look("EXP-999", "fact")

    def test_a_number_never_recorded_means_unknown(self):
        self.assertTrue(self.memory.ask("觀測 777777 步會怎樣？")["unknown"])
        self.assertTrue(self.memory.ask("zzz qqq")["unknown"])

    def test_versions_with_the_same_name_stay_apart(self):
        drafts = [s for s in self.data["study"] if s["state"] != "published" and s["id"].startswith("CAND")]
        self.assertTrue(drafts)
        for s in drafts:
            self.assertEqual(self.memory.look(s["id"], "fact")["state"], s["state"])
        for s in self.data["study"]:   # A study is the same as itself and as no other.
            self.assertEqual(M.relate(s, self.data["study"])[:2], ("same", s["id"]))

    def test_one_changed_condition_is_near_not_same(self):
        study = next(s for s in self.data["study"] if s["id"] == "EXP-006")
        for field, value in (("steps", "2048"), ("size", "512 節點、2048 條邊"), ("density", "約 14%"),
                             ("levels", [*study["levels"], "small-world"])):
            with self.subTest(field):
                self.assertEqual(M.relate(dict(study, **{field: value}), self.data["study"])[0], "near")

    def test_numbers(self):
        self.assertEqual(M.numbers("1/16"), M.numbers("6.25%"))
        self.assertEqual(M.numbers("4,096"), M.numbers("4096"))
        self.assertEqual(sum(M.numbers("0/0").values()), 2)

    def test_same_question_same_answer(self):
        q = "三維小世界比較常重複嗎？"
        self.assertEqual(self.memory.ask(q), M.Memory().ask(q))


if __name__ == "__main__":
    unittest.main()
