from copy import deepcopy

import pytest

from tools import origin as O, tasks as T


def items():
    return deepcopy(O.load())


def test_page_and_record_agree():
    O.check(items(), T.load())
    assert (O.ROOT / O.PAGE).read_text(encoding="utf-8") == O.page(items(), T.load())


@pytest.mark.parametrize("change, message", [
    (lambda i: i.pop(40), "appear once"),
    (lambda i: i.append(deepcopy(i[-1])), "appear once"),
    (lambda i: i[35].update(to=[]), "no valid current task"),
    (lambda i: i[35].update(to=["UL-999"]), "no valid current task"),
    (lambda i: i[35].update(accept="文件已完成"), "add up"),
    (lambda i: i[35].update(accept="文件已完成", clauses=[dict(text="文件已完成", task="UL-075", proof=[])]),
     "wording changed"),
    (lambda i: i[35].update(goal="寫完文件"), "wording changed"),
    (lambda i: i[35].update(note=""), "explain"),
    (lambda i: i[0].update(code=["lab/absent.py"]), "missing file"),
    (lambda i: i[0].update(tests=[], evidence=[]), "without evidence"),
    (lambda i: i[0].update(relation="完成"), "unknown relation"),
    (lambda i: i[29]["clauses"].pop(), "add up"),
    (lambda i: i[29]["clauses"][1].update(text="圖已接入"), "add up"),
    (lambda i: i[29]["clauses"][1].update(task="UL-041"), "not listed"),
    (lambda i: i[29]["clauses"][1].update(proof=["tests/test_graph.py::test_absent"]), "no such evidence"),
    (lambda i: i[29]["clauses"][1].update(proof=["tests/test_graph.py"]), "no such evidence"),
    (lambda i: i[29]["clauses"][1].update(proof=["docs/absent.md"]), "no such evidence"),
    (lambda i: i[29]["clauses"][1].update(proof=[]), "UL-039 is done without proof"),
    (lambda i: i[29]["clauses"][1].update(missing="沒有接過"), "UL-039 is done without proof"),
    (lambda i: i[29]["clauses"][1].update(missing=" "), "say what is missing"),
    (lambda i: i[29]["clauses"][1].update(note="x"), "wrong clause fields"),
    (lambda i: i[30].update(to=["UL-033", "UL-035", "UL-036"]), "not listed"),
    (lambda i: i[18].update(to=["UL-019"]), "the note relies on UL-041"),
])
def test_lost_or_altered_requirements_are_rejected(change, message):
    rows = items()
    change(rows)
    with pytest.raises(ValueError, match=message):
        O.check(rows, T.load())


def test_original_item_waits_for_every_task_that_carries_it():
    known = {t["id"]: deepcopy(t) for t in T.load()}
    report = items()[26]
    for clause in report["clauses"]:
        clause.pop("missing", None)
        clause["proof"] = ["docs/PROGRESS.md"]
    assert report["to"] == ["UL-027", "UL-074", "UL-085"]
    known["UL-074"]["status"] = "planned"
    assert O.state(report, known) == "active"
    known["UL-074"]["status"] = "blocked"
    assert O.state(report, known) == "blocked"
    known["UL-074"]["status"] = "done"
    assert O.state(report, known) == "done"
    report["clauses"][1]["proof"] = []
    assert O.state(report, known) == "active"


@pytest.mark.parametrize("name", ["UL-041", "UL-043", "UL-074", "UL-075", "UL-050", "UL-072"])
def test_no_task_can_finish_before_its_original_clauses_are_proven(name):
    """Marking the task done is not enough, whatever its own acceptance text says."""
    rows, tasks = items(), T.load()
    carried = [c for i in rows for c in i["clauses"] if c["task"] == name]
    assert carried
    next(t for t in tasks if t["id"] == name)["status"] = "done"
    carried[0]["proof"] = []
    with pytest.raises(ValueError, match=f"{name} is done without proof"):
        O.check(rows, tasks)


def test_items_once_marked_finished_too_early_stay_open():
    """The audit of 2027-01-02 reopened these. Each waits for a named piece of evidence."""
    known, rows = {t["id"]: t for t in T.load()}, {i["id"]: i for i in items()}
    for name, owner in (("UL-009", "UL-074"), ("UL-014", "UL-075"), ("UL-027", "UL-074"),
                        ("UL-028", "UL-074"), ("UL-031", "UL-041"), ("UL-036", "UL-075")):
        assert owner in {c["task"] for c in rows[name]["clauses"]}
        if known[owner]["status"] != "done":
            assert O.state(rows[name], known) != "done"
