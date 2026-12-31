"""Trace the original 83-item proposal to the current task list. Standard library only.

python tools/origin.py --write   Rebuild docs/TRACEABILITY.md
python tools/origin.py --check   Fail when the record, the page or a listed file disagrees
"""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tomllib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import tasks as current

ROOT = Path(__file__).resolve().parents[1]
PAGE = "docs/TRACEABILITY.md"
COUNT = 83
RELATIONS = ("對應", "合併", "拆分", "延後", "缺失")
FIELDS = {"id", "title", "package", "goal", "accept", "to", "relation", "note", "code", "tests",
          "evidence"}
# Digest of the wording as received. A changed or dropped requirement cannot pass unnoticed.
WORDING = "ab72abbf39577c68d668c323b6f8a9a504f2c2a778395a0c3fcde6f2bc315950"
STAGES = (("M1", 1, 20), ("M2", 21, 28), ("M3", 29, 37), ("M4", 38, 46), ("M5", 47, 58),
          ("M6", 59, 69), ("M7", 70, 83))
STATUS = {"done": "已驗收", "active": "進行中", "blocked": "受阻", "planned": "未開始"}


def load(root=ROOT):
    return tomllib.loads((root / "docs/origin-tasks.toml").read_text(encoding="utf-8"))["origin"]


def wording(items):
    return sha256(json.dumps([[i[k] for k in ("id", "title", "package", "goal", "accept")]
                              for i in items], ensure_ascii=False).encode()).hexdigest()


def check(items, tasks, root=ROOT):
    if [i.get("id") for i in items] != [f"UL-{n:03}" for n in range(1, COUNT + 1)]:
        raise ValueError("Every original item must appear once, in order")
    known = {t["id"]: t for t in tasks}
    for item in items:
        name = "original " + item["id"]
        if set(item) != FIELDS:
            raise ValueError(f"{name}: wrong fields {sorted(set(item) ^ FIELDS)}")
        if item["relation"] not in RELATIONS:
            raise ValueError(f"{name}: unknown relation")
        if not item["to"] or len(set(item["to"])) != len(item["to"]) or not set(item["to"]) <= set(known):
            raise ValueError(f"{name}: no valid current task")
        if item["relation"] != "對應" and not item["note"].strip():
            raise ValueError(f"{name}: explain the difference")
        for path in item["code"] + item["tests"] + item["evidence"]:
            if not (root / path).is_file():
                raise ValueError(f"{name}: missing file {path}")
        if state(item, known) == "done" and not item["tests"] + item["evidence"]:
            raise ValueError(f"{name}: done without evidence")
    if wording(items) != WORDING:
        raise ValueError("The original wording changed")


def state(item, known):
    """An original item is done only when every task that carries it is done."""
    found = {known[name]["status"] for name in item["to"]}
    if len(found) == 1:
        return found.pop()
    return "blocked" if "blocked" in found else "active"


def links(paths):
    return "<br>".join(f"[{Path(p).name}](../{p})" for p in paths) or "尚無"


def cell(text):
    return text.replace("|", "\\|")


def page(items, tasks):
    known = {t["id"]: t for t in tasks}
    gates = {t["stage"]: t["id"] for t in tasks if t.get("gate")}
    out = ["# 原始 83 項工作的去向", "",
           "由 tools/origin.py 產生，請勿手改。原文與對照在 [origin-tasks.toml](origin-tasks.toml)，"
           "進度只看 [tasks.toml](tasks.toml)。", "",
           "原案與現行表都用 UL 編號，029 起意義不同。原案項目的所有現行任務都驗收後，才標為已驗收。"
           "各項大小不同，項數不代表研究完成率，階段以驗收項為準。", "",
           "關係的意思：對應是一項接一項，合併是多項併成一項，拆分是一項分成多項，延後是部分內容移到較晚的階段，"
           "缺失是原本沒有去向，現在已補成任務。", ""]
    for stage, first, last in STAGES:
        rows = items[first - 1:last]
        out += [f"## {stage}", "", "### 去向", "",
                "| 原案 | 原始研究目標 | 現行編號 | 關係 | 現行交付內容 | 差異與缺口 |",
                "|---|---|---|---|---|---|"]
        for item in rows:
            deliver = "<br>".join(f"{n[3:]} {known[n].get('deliver', known[n]['title'])}" for n in item["to"])
            out.append("| " + " | ".join(map(cell, (
                item["id"][3:], f"**{item['title']}**<br>{item['goal']}",
                "<br>".join(item["to"]), item["relation"], deliver, item["note"] or "無"))) + " |")
        out += ["", "### 證據與進度", "",
                "| 原案 | 狀態 | 程式 | 測試證據 | 研究證據 | 原始驗收條件 | 階段驗收項 | 完成提交 | 下一步 |",
                "|---|---|---|---|---|---|---|---|---|"]
        for item in rows:
            linked = [known[n] for n in item["to"]]
            now = state(item, known)
            waiting = [f"{t['id']} {t['next']}" for t in linked if t["status"] != "done"]
            out.append("| " + " | ".join(map(cell, (
                item["id"][3:], STATUS[now], links(item["code"]), links(item["tests"]),
                links(item["evidence"]), item["accept"],
                "<br>".join(dict.fromkeys(gates[t["stage"]] for t in linked)),
                "<br>".join(c for t in linked if t["status"] == "done" for c in t["commit"]) or "尚無",
                "<br>".join(waiting) or "無"))) + " |")
        out.append("")
    carried = {n for i in items for n in i["to"]}
    out += ["## 原案沒有的現行任務", "", "| 現行編號 | 任務 | 來源 |", "|---|---|---|"]
    out += [f"| {t['id']} | {cell(t['title'])} | {cell(t['origin'])} |" for t in tasks if t["id"] not in carried]
    return "\n".join(out) + "\n"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        items, tasks = load(), current.load()
        check(items, tasks)
        text = page(items, tasks)
        if "--write" in sys.argv:
            (ROOT / PAGE).write_text(text, encoding="utf-8", newline="\n")
        elif (ROOT / PAGE).read_text(encoding="utf-8") != text:
            raise ValueError(f"{PAGE} is out of date. Run python tools/origin.py --write")
    except (ValueError, KeyError, OSError) as error:
        print(f"Origin check failed: {error}", file=sys.stderr)
        return 1
    print(f"原始 {len(items)} 項都有去向。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
