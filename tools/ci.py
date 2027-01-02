"""Record which passing CI run covered each finished task. Standard library only.

python tools/ci.py --record   Ask GitHub for passing runs and write docs/ci.toml
tools/tasks.py reads that file offline. A task counts as covered when the tested commit
already contains every commit of the task.
"""
import json
from pathlib import Path
import subprocess
import sys
import tomllib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import tasks as current

ROOT = Path(__file__).resolve().parents[1]
RECORD = "docs/ci.toml"


def git(*args):
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else None


class History:
    """Ancestry of HEAD from one Git call, so a check of every task stays fast."""
    def __init__(self, listing):
        self.parents = {c: p for c, *p in (line.split() for line in listing.splitlines())}
        self.known = {}

    def full(self, name):
        if name in self.parents:
            return name
        found = [c for c in self.parents if c.startswith(name)] if len(name) >= 7 else []
        return found[0] if len(found) == 1 else None

    def above(self, name):
        """The commit itself and everything it builds on."""
        if name not in self.known:
            seen, todo = set(), [name]
            while todo:
                commit = todo.pop()
                if commit not in seen and commit in self.parents:
                    seen.add(commit)
                    todo += self.parents[commit]
            self.known[name] = seen
        return self.known[name]

    def contains(self, name, commits):
        name, wanted = self.full(name), [self.full(c) for c in commits]
        return bool(name and commits) and None not in wanted and set(wanted) <= self.above(name)


def history(ref="HEAD"):
    listing = git("rev-list", "--parents", ref)
    return History(listing) if listing else None


def load(root=ROOT):
    path = root / RECORD
    return tomllib.loads(path.read_text(encoding="utf-8"))["task"] if path.is_file() else {}


def covered(task, record, past):
    """A record alone is not enough. Its commit has to contain the work."""
    run = record.get(task["id"])
    return bool(run) and past.contains(run["commit"], task["commit"])


def choose(tasks, runs, past):
    """The earliest passing run for each task that names its commits."""
    runs = sorted(runs, key=lambda r: r["createdAt"])
    out = {}
    for task in tasks:
        run = next((r for r in runs if past.contains(r["headSha"], task["commit"])), None)
        if run:
            out[task["id"]] = dict(run=run["databaseId"], commit=run["headSha"], at=run["createdAt"])
    return out


def write(found):
    lines = ["# 由 python tools/ci.py --record 產生，請勿手改。",
             "# 每項任務最早一次涵蓋其全部提交、且通過的 CI。run 是 GitHub Actions 的執行編號。", ""]
    for name, run in found.items():
        lines += [f"[task.{name}]", f"run = {run['run']}", f'commit = "{run["commit"]}"',
                  f'at = "{run["at"]}"', ""]
    return "\n".join(lines)


def main():
    if "--record" not in sys.argv:
        raise SystemExit(__doc__)
    answer = subprocess.run(
        ["gh", "run", "list", "--status", "success", "--workflow", "Verification", "--limit", "500",
         "--json", "databaseId,headSha,createdAt"], cwd=ROOT, capture_output=True, text=True)
    if answer.returncode:
        raise SystemExit("GitHub 無法查詢，未改動紀錄：" + answer.stderr.strip())
    found = choose(current.load(), json.loads(answer.stdout), history())
    (ROOT / RECORD).write_text(write(found), encoding="utf-8", newline="\n")
    print(f"{len(found)} 項任務有通過的 CI 紀錄。")


if __name__ == "__main__":
    main()
