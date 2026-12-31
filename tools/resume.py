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


def verify_append(previous, latest, changed=False):
    """Corrections are new sections, never edits to earlier evidence."""
    prefix = previous.rstrip()
    if latest.rstrip() == prefix:
        if changed:
            raise ValueError("Research changed without a handoff")
        return
    if not latest.startswith(prefix + "\n") or not latest[len(prefix):].lstrip().startswith("## "):
        raise ValueError("Handoff removed or rewritten. Append a correction instead")


def coverage(root=ROOT):
    text = (root / "docs/COVERAGE.md").read_text(encoding="utf-8")
    rows = [line.split("|")[1:-1] for line in text.splitlines() if line.startswith("| G")]
    for key in (f"G{i:02}" for i in range(1, 33)):
        found = [row for row in rows if row and row[0].strip() == key]
        if len(found) != 1 or len(found[0]) != 5 or not all(s.strip() for s in found[0]):
            raise ValueError(f"Missing or incomplete requirement: {key}")
        if not LINK.search(found[0][2]):
            raise ValueError(f"Missing requirement destination: {key}")


def history():
    if not (ROOT / ".git").exists():
        print("未驗：沒有 Git 歷史，只檢查目前文件。")
        return
    paths = ("lab", "reference", "web/src")
    head = git("show", "HEAD:" + LOG)
    changed = git("status", "--porcelain", "--untracked-files=all", "--", *paths)
    verify_append(head, (ROOT / LOG).read_text(encoding="utf-8"), bool(changed))
    if git("rev-parse", "--is-shallow-repository") == "true":
        print("未驗：淺層複本缺少完整歷史。")
        return
    # Compare every first-parent change since the last pre-guard handoff.
    baseline = "81c75f1df2737513ea66d0b2feba48aa9e6ac68f"
    if git("merge-base", baseline, "HEAD") != git("rev-parse", baseline):
        raise ValueError("Missing handoff baseline")
    previous = git("show", baseline + ":" + LOG)
    for commit in git("rev-list", "--reverse", "--first-parent", baseline + "..HEAD").splitlines():
        latest = git("show", commit + ":" + LOG)
        changed = git("diff", "--name-only", commit + "^1", commit, "--", *paths)
        verify_append(previous, latest, bool(changed))
        previous = latest


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8" if not sys.stdout.isatty() else sys.stdout.encoding,
                               errors="replace")
    try:
        entry = current()
        links()
        coverage()
        history()
        print("未驗：歷史測試數量未由執行輸出獨立核對。")
    except (ValueError, OSError, RuntimeError) as error:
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
