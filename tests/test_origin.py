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
    (lambda i: i[35].update(accept="文件已完成"), "wording changed"),
    (lambda i: i[35].update(note=""), "explain"),
    (lambda i: i[0].update(code=["lab/absent.py"]), "missing file"),
    (lambda i: i[0].update(tests=[], evidence=[]), "without evidence"),
    (lambda i: i[0].update(relation="完成"), "unknown relation"),
])
def test_lost_or_altered_requirements_are_rejected(change, message):
    rows = items()
    change(rows)
    with pytest.raises(ValueError, match=message):
        O.check(rows, T.load())


def test_original_item_waits_for_every_task_that_carries_it():
    known = {t["id"]: deepcopy(t) for t in T.load()}
    report = items()[26]
    assert report["to"] == ["UL-027", "UL-074"]
    known["UL-074"]["status"] = "planned"
    assert O.state(report, known) == "active"
    known["UL-074"]["status"] = "blocked"
    assert O.state(report, known) == "blocked"
    known["UL-074"]["status"] = "done"
    assert O.state(report, known) == "done"
