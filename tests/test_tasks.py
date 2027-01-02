from copy import deepcopy
from pathlib import Path

import pytest

from tools import ci, tasks as T

ROOT = Path(__file__).resolve().parents[1]
PROGRESS = (ROOT / "docs/PROGRESS.md").read_text(encoding="utf-8")
COVERAGE = (ROOT / "docs/COVERAGE.md").read_text(encoding="utf-8")


def rows():
    return deepcopy(T.load())


def row(tasks, name):
    return next(t for t in tasks if t["id"] == name)


def test_done_needs_a_covering_ci_run_and_main():
    tasks = rows()
    with pytest.raises(ValueError, match="UL-001: done without a passing CI run"):
        T.check(tasks, PROGRESS, COVERAGE, tested=lambda t: False)
    with pytest.raises(ValueError, match="UL-039: done before its commits reached main"):
        T.check(tasks, PROGRESS, COVERAGE, integrated=lambda t: t["id"] != "UL-039")


def test_ci_run_counts_only_when_it_contains_the_work():
    #   a - b - d (merge)      c is on another branch
    #    \- c -/
    a, b, c, d = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)
    past = ci.History(f"{d} {b} {c}\n{c} {a}\n{b} {a}\n{a}")
    runs = [dict(databaseId=n, headSha=s, createdAt=str(n)) for n, s in enumerate((a, b, d, "e" * 40))]
    task = lambda *commits: dict(id="UL-001", commit=list(commits))
    pick = lambda *commits: ci.choose([task(*commits)], runs, past).get("UL-001", {}).get("run")
    assert (pick(a), pick(b), pick(c), pick(b, c)) == (0, 1, 2, 2)
    assert pick() is None and pick("f" * 40) is None
    assert ci.covered(task(a[:7]), {"UL-001": dict(commit=b)}, past)
    assert not ci.covered(task(c[:7]), {"UL-001": dict(commit=b)}, past)  # Tested, but without the work.
    assert not ci.covered(task(a), {}, past)


def test_steps_are_read_from_files_and_git_not_from_the_status():
    task = dict(row(rows(), "UL-083"), status="done", commit=["0" * 7])
    steps = dict(T.progress_of(task, ci.git, {}, ci.History(""), None))
    assert steps["已設計"] and steps["已驗收"]
    assert not any(steps[k] for k in ("已有測試", "已提交", "CI 通過", "已整合到 main"))
    assert T.named_files("lab/exp005.py、exp005_analysis.py，公開表 005.md") == [
        "lab/exp005.py", "lab/exp005_analysis.py", "lab/005.md"]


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
    (lambda t: row(t, "UL-040").update(status="done", tests="x", result="x", commit=[]), "without a commit"),
    (lambda t: row(t, "UL-083").update(status="done", tests="x", result="x", commit=["abc1234"]),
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
