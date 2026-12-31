"""Check and count the one formal task list. Standard library only, no writes."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
import tomllib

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


def check(tasks, progress, coverage="", known_commit=lambda name: True):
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


def in_history(name):
    if not re.fullmatch(r"[0-9a-f]{7,40}", name):
        return False
    return subprocess.run(["git", "merge-base", "--is-ancestor", name, "HEAD"], cwd=ROOT,
                          capture_output=True).returncode == 0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        tasks = load()
        check(tasks, (ROOT / "docs/PROGRESS.md").read_text(encoding="utf-8"),
              (ROOT / "docs/COVERAGE.md").read_text(encoding="utf-8"),
              in_history if (ROOT / ".git").exists() else lambda name: True)
    except (ValueError, KeyError, OSError) as error:
        print(f"Task list check failed: {error}", file=sys.stderr)
        return 1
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
