"""Check and count the one formal task list. Standard library only, no writes.

python tools/tasks.py           Counts, current work and what can start
python tools/tasks.py UL-041    One task: how far it really is, and the original clauses it carries
python tools/tasks.py --check   Counts only, non-zero when the list contradicts itself
"""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
import tomllib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
STATUS = ("done", "active", "blocked", "planned")
STAGES = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")
BASE = ("id", "title", "stage", "track", "origin", "depends", "status", "commit")
# Older items keep these in the same-numbered handoff section.
FULL = ("question", "deliver", "accept", "falsify", "budget", "tests", "result", "next")
LAST_OLD = 30


def load(root=ROOT):
    return tomllib.loads((root / "docs/tasks.toml").read_text(encoding="utf-8"))["task"]


def upstream(tasks):
    """Every direct and indirect dependency. Rejects unknown names and loops."""
    depends = {t["id"]: t["depends"] for t in tasks}
    done, open_ = {}, set()

    def visit(name):
        if name in done:
            return done[name]
        if name in open_:
            raise ValueError(f"{name}: circular dependency")
        open_.add(name)
        found = set()
        for other in depends[name]:
            if other not in depends:
                raise ValueError(f"{name}: unknown dependency {other}")
            found |= {other} | visit(other)
        open_.remove(name)
        done[name] = found
        return found

    for name in depends:
        visit(name)
    return done


def check(tasks, progress, coverage="", known_commit=lambda name: True,
          tested=lambda task: True, integrated=lambda task: True):
    ids = [t.get("id") for t in tasks]
    if ids != [f"UL-{i:03}" for i in range(1, len(ids) + 1)]:
        raise ValueError("Task ids must be unique, in order and without gaps")
    status = {}
    for task in tasks:
        name, old = task["id"], int(task["id"][3:]) <= LAST_OLD
        wanted = set(BASE) | (set() if old else set(FULL))
        if set(task) - {"gate"} != wanted:
            raise ValueError(f"{name}: wrong fields {sorted(set(task) ^ wanted)}")
        if task["status"] not in STATUS or task["stage"] not in STAGES:
            raise ValueError(f"{name}: unknown status or stage")
        may_wait = {"tests", "result"} if task["status"] != "done" else set()
        for key in wanted - {"depends", "commit"} - may_wait:
            if not isinstance(task[key], str) or not task[key].strip():
                raise ValueError(f"{name}: empty {key}")
        status[name] = task["status"]
    origins = " ".join(t["origin"] for t in tasks)
    homeless = [g for g in re.findall(r"(?m)^\| (G\d\d) ", coverage) if g not in origins]
    if homeless:
        raise ValueError(f"Requirements without a task: {homeless}")
    above = upstream(tasks)
    for task in tasks:
        name = task["id"]
        if task["status"] != "done":
            continue
        if not task["commit"] or not all(known_commit(c) for c in task["commit"]):
            raise ValueError(f"{name}: done without a commit in this history")
        if not tested(task):
            raise ValueError(f"{name}: done without a passing CI run that contains its commits")
        if not integrated(task):
            raise ValueError(f"{name}: done before its commits reached main")
        if not re.search(rf"(?m)^## .*{name}\b", progress):
            raise ValueError(f"{name}: done without a handoff section")
        unfinished = [n for n in task["depends"] if status[n] != "done"]
        if unfinished:
            raise ValueError(f"{name}: done before {unfinished}")
    for stage in STAGES:
        gates = [t["id"] for t in tasks if t["stage"] == stage and t.get("gate") is True]
        if len(gates) != 1:
            raise ValueError(f"{stage}: needs exactly one gate")
        missed = {t["id"] for t in tasks if t["stage"] == stage} - above[gates[0]] - set(gates)
        if missed:
            raise ValueError(f"{gates[0]}: gate does not wait for {sorted(missed)}")


def ready(tasks):
    status = {t["id"]: t["status"] for t in tasks}
    return [t for t in tasks if t["status"] == "planned"
            and all(status[n] == "done" for n in t["depends"])]


def named_files(text):
    """Repository paths written in a deliver or tests field. Names beside a path share its folder."""
    out, folder = [], ""
    for part in re.findall(r"[\w./-]+", text, re.ASCII):
        if "/" in part:
            folder = part.rsplit("/", 1)[0]
        elif re.search(r"\.(py|md|json|toml|csv|tsx?|js)$", part) and folder:
            part = f"{folder}/{part}"
        else:
            continue
        out.append(part.rstrip("./"))
    return out


def progress_of(task, git, record, past, main):
    """How far one task has come. Each step is read from files or Git, never from its status."""
    from tools import ci
    files, tests = named_files(task.get("deliver", "")), named_files(task.get("tests", ""))
    there = lambda names: bool(names) and all((ROOT / n).exists() for n in names)
    clean = there(files) and git("status", "--porcelain", "--", *files, *tests) == "" and all(
        git("ls-files", "--", n) for n in files + tests)
    return (("已設計", bool(task.get("accept", "").strip() and task.get("falsify", "").strip())),
            ("已實作（交付的檔案都在）", there(files)), ("已有測試", there(tests)), ("已提交", clean),
            ("CI 通過", ci.covered(task, record, past)),
            ("已整合到 main", main.contains(main.head, task["commit"]) if main else False),
            ("已驗收", task["status"] == "done"))


def describe(task, steps, items):
    print(f"{task['id']} {task['title']}")
    for name, reached in steps:
        print(f"  {'✓' if reached else '✗'} {name}")
    from tools import origin
    carried = [(i["id"], c) for i in items for c in i["clauses"] if c["task"] == task["id"]]
    if carried:
        print("  承接的原始驗收條件，全部有證據才能完成：")
        for name, clause in carried:
            print(f"    原案 {name[3:]} {origin.standing(clause)}")
    for key in ("accept", "falsify", "result", "next"):
        if task.get(key):
            print(f"  {key}：{task[key]}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from tools import ci, origin
    try:
        tasks, record = load(), ci.load()
        past = ci.history()
        # A feature branch in CI may have no local main. Then only the remote one can answer.
        main_ = next((h for h in map(ci.history, ("origin/main", "main")) if h), None)
        if main_:
            main_.head = next(iter(main_.parents))
        rules = dict(known_commit=past.full, tested=lambda t: ci.covered(t, record, past)) if past else {}
        if main_:
            rules["integrated"] = lambda t: main_.contains(main_.head, t["commit"])
        check(tasks, (ROOT / "docs/PROGRESS.md").read_text(encoding="utf-8"),
              (ROOT / "docs/COVERAGE.md").read_text(encoding="utf-8"), **rules)
    except (ValueError, KeyError, OSError) as error:
        print(f"Task list check failed: {error}", file=sys.stderr)
        return 1
    chosen = [t for t in tasks if t["id"] in sys.argv]
    if chosen:
        for task in chosen:
            describe(task, progress_of(task, ci.git, record, past or ci.History(""), main_), origin.load())
        return 0
    print("階段  已驗收／項數  階段驗收")
    for stage in STAGES:
        rows = [t for t in tasks if t["stage"] == stage]
        count = Counter(t["status"] for t in rows)
        gate = next(t for t in rows if t.get("gate"))
        print(f"{stage}    {count['done']}/{len(rows)}  {gate['id']} {gate['status']}")
    print("各項大小不同，項數不是研究完成率。階段以驗收項為準。")
    if "--check" not in sys.argv:
        for label, rows in (("進行中", [t for t in tasks if t["status"] == "active"]),
                            ("受阻", [t for t in tasks if t["status"] == "blocked"]),
                            ("可以開始", ready(tasks))):
            print(f"\n{label}")
            for task in rows:
                print(f"{task['id']} {task['title']}。下一步：{task['next']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
