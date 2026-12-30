"""Show the latest handoff and Git context. Standard library only, no writes."""
from datetime import date
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LOG = "docs/PROGRESS.md"
FIELDS = ("完成", "證據", "教訓", "下一步", "驗收")
LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def current(root=ROOT):
    text = (root / LOG).read_text(encoding="utf-8")
    blocks = re.split(r"(?m)(?=^## )", text)[1:]
    if not blocks:
        raise ValueError("Missing progress entries")
    plan = (root / "docs/PLAN.md").read_text(encoding="utf-8")
    stages = set(re.findall(r"^### (M\d+)\s", plan, re.M))
    previous = date.min
    for block in blocks:
        title = block.splitlines()[0]
        when, stage, subject = title[3:].split(" | ", 2)
        if date.fromisoformat(when) < previous or stage not in stages or not subject.strip():
            raise ValueError(f"Unknown stage, reversed date or empty title: {title}")
        previous = date.fromisoformat(when)
        for field in FIELDS:
            lines = re.findall(f"^- {field}：(.*)$", block, re.M)
            if len(lines) != 1 or not lines[0].strip():
                raise ValueError(f"{title}: expected one nonempty {field}")
            if field == "證據" and not LINK.search(lines[0]):
                raise ValueError(f"{title}: include a link to evidence")
    return blocks[-1].strip()


def links(root=ROOT):
    pages = [root / f for f in ("AGENTS.md", "CLAUDE.md", "README.md", "CONTRIBUTING.md")]
    for path in [*pages, *(root / "docs").rglob("*.md")]:
        for target in LINK.findall(path.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "#")):
                continue
            dest = (path.parent / target.split("#")[0]).resolve()
            if not dest.is_relative_to(root.resolve()) or not dest.is_file():
                raise ValueError(f"Broken file link in {path.name}: {target}")


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                            encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8" if not sys.stdout.isatty() else sys.stdout.encoding,
                               errors="replace")
    try:
        entry = current()
        links()
    except (ValueError, OSError) as error:
        print(f"Project memory check failed: {error}", file=sys.stderr)
        return 1
    if "--check" in sys.argv:
        print("Project memory: valid stages, handoff fields and local file links.")
        return 0
    print(entry)
    try:
        print("\n工作樹\n" + git("status", "-sb"))
        print("\n最近提交\n" + git("log", "-4", "--oneline"))
        last = git("log", "-1", "--format=%H", "--", LOG)
        if last:
            paths = git("diff", "--name-only", last, "--", "lab", "web/src", "reference")
            if paths:
                print("\n上次交接後有變更，接手前請核對\n" + paths)
    except (RuntimeError, OSError) as error:
        print(f"Git context unavailable: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
