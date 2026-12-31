from copy import deepcopy
from pathlib import Path

import pytest

from tools import tasks as T

ROOT = Path(__file__).resolve().parents[1]
PROGRESS = (ROOT / "docs/PROGRESS.md").read_text(encoding="utf-8")
COVERAGE = (ROOT / "docs/COVERAGE.md").read_text(encoding="utf-8")


def rows():
    return deepcopy(T.load())


def row(tasks, name):
    return next(t for t in tasks if t["id"] == name)


def test_current_list_is_complete():
    T.check(rows(), PROGRESS, COVERAGE)


def test_original_and_repository_numbers_are_not_mixed():
    tasks = rows()
    # The proposal used 030 and 031 for the shared engine and 3D work.
    for name in ("UL-030", "UL-031"):
        assert "不是同一件事" in row(tasks, name)["origin"]
    assert "原案 UL-030" in row(tasks, "UL-033")["origin"]
    assert "原案 UL-031" in row(tasks, "UL-035")["origin"]


@pytest.mark.parametrize("change, message", [
    (lambda t: t.pop(5), "without gaps"),
    (lambda t: t.append(deepcopy(t[-1])), "without gaps"),
    (lambda t: row(t, "UL-040").pop("falsify"), "wrong fields"),
    (lambda t: row(t, "UL-040").update(accept=" "), "empty accept"),
    (lambda t: row(t, "UL-040").update(status="almost"), "unknown status"),
    (lambda t: row(t, "UL-040").update(depends=["UL-999"]), "unknown dependency"),
    (lambda t: row(t, "UL-034").update(depends=["UL-036"]), "circular"),
    (lambda t: row(t, "UL-040").update(status="done", tests="x", result="x"), "without a commit"),
    (lambda t: row(t, "UL-040").update(status="done", tests="x", result="x", commit=["abc1234"]),
     "without a handoff"),
    (lambda t: row(t, "UL-030").update(commit=[]), "without a commit"),
    (lambda t: row(t, "UL-058").update(depends=["UL-057"]), "gate does not wait"),
    (lambda t: row(t, "UL-058").pop("gate"), "exactly one gate"),
    (lambda t: row(t, "UL-012").update(origin="與原案同編號"), "without a task"),
])
def test_bad_lists_are_rejected(change, message):
    tasks = rows()
    change(tasks)
    with pytest.raises(ValueError, match=message):
        T.check(tasks, PROGRESS, COVERAGE)


def test_done_needs_known_commit_and_finished_dependencies():
    with pytest.raises(ValueError, match="without a commit"):
        T.check(rows(), PROGRESS, COVERAGE, lambda name: name != "9c0a21e")
    tasks = rows()
    row(tasks, "UL-029")["status"] = "planned"
    with pytest.raises(ValueError, match="done before"):
        T.check(tasks, PROGRESS, COVERAGE)


def test_restored_items_block_their_stage():
    above = T.upstream(rows())
    for gate, names in {"UL-043": (74, 75), "UL-049": (76, 77), "UL-058": (78, 79),
                        "UL-065": (80, 81, 82), "UL-072": (83, 84)}.items():
        assert {f"UL-{n:03}" for n in names} <= above[gate]
    assert "UL-084" in above["UL-069"]  # The questions are fixed before training starts.
