"""Trace the original 83-item proposal to the current task list. Standard library only.

python tools/origin.py --write   Rebuild docs/TRACEABILITY.md
python tools/origin.py --check   Fail when the record, the page or a listed file disagrees
"""
from hashlib import sha256
import json
import re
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
FIELDS = {"id", "title", "package", "goal", "accept", "clauses", "to", "relation", "note", "code",
          "tests", "evidence"}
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


def plain(text):
    return re.sub(r"[\s，。、；]", "", text)


def proven(clause):
    return bool(clause["proof"]) and "missing" not in clause


def exists(proof, root):
    """A file, or a named test inside it."""
    path, _, name = proof.partition("::")
    if not (root / path).is_file():
        return False
    if not name:
        return path.startswith("docs/")  # A test file alone does not say which test.
    text = (root / path).read_text(encoding="utf-8")
    return (f"def {name}(" if path.endswith(".py") else f"test('{name}'") in text


def check_clauses(item, known, root):
    """Every sentence of the original acceptance has one owner, and an owner may not finish early."""
    name = "original " + item["id"]
    # Compared without punctuation, so that a sentence can be split at a comma.
    if plain("".join(c["text"] for c in item["clauses"])) != plain(item["accept"]):
        raise ValueError(f"{name}: clauses do not add up to the original acceptance")
    for clause in item["clauses"]:
        if not {"text", "task", "proof"} <= set(clause) <= {"text", "task", "proof", "missing"}:
            raise ValueError(f"{name}: wrong clause fields")
        if clause["task"] not in item["to"]:
            raise ValueError(f"{name}: {clause['task']} carries a clause but is not listed")
        if not str(clause.get("missing", "x")).strip():
            raise ValueError(f"{name}: say what is missing")
        for proof in clause["proof"]:
            if not exists(proof, root):
                raise ValueError(f"{name}: no such evidence {proof}")
        if known[clause["task"]]["status"] == "done" and not proven(clause):
            raise ValueError(f"{name}: {clause['task']} is done without proof of 「{clause['text']}」")
    for other in re.findall(r"UL-\d{3}", item["note"]):
        if other not in item["to"]:
            raise ValueError(f"{name}: the note relies on {other}, which is not listed")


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
        check_clauses(item, known, root)
        for path in item["code"] + item["tests"] + item["evidence"]:
            if not (root / path).is_file():
                raise ValueError(f"{name}: missing file {path}")
        if state(item, known) == "done" and not item["tests"] + item["evidence"]:
            raise ValueError(f"{name}: done without evidence")
    if wording(items) != WORDING:
        raise ValueError("The original wording changed")


def state(item, known):
    """An original item is done only when every task that carries it is done and every clause proven."""
    found = {known[name]["status"] for name in item["to"]}
    if found == {"done"} and not all(map(proven, item["clauses"])):
        return "active"
    if len(found) == 1:
        return found.pop()
    return "blocked" if "blocked" in found else "active"


def links(paths):
    return "<br>".join(f"[{Path(p).name}](../{p})" for p in paths) or "尚無"


def standing(clause):
    if proven(clause):
        return f"✓ {clause['text']}"
    return f"✗ {clause['text']}（{clause['task']}，{clause.get('missing', '尚無證據')}）"


def cell(text):
    return text.replace("|", "\\|")


def page(items, tasks):
    known = {t["id"]: t for t in tasks}
    gates = {t["stage"]: t["id"] for t in tasks if t.get("gate")}
    out = ["# 原始 83 項工作的去向", "",
           "由 tools/origin.py 產生，請勿手改。原文與對照在 [origin-tasks.toml](origin-tasks.toml)，"
           "進度只看 [tasks.toml](tasks.toml)。", "",
           "原案與現行表都用 UL 編號，029 起意義不同。原案項目的所有現行任務都驗收，而且每一句驗收條件都有證據，"
           "才標為已驗收。✓ 表示該句有證據，✗ 表示還缺。"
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
                links(item["evidence"]), "<br>".join(map(standing, item["clauses"])),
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
    clauses = [c for i in items for c in i["clauses"]]
    known = {t["id"]: t for t in tasks}
    print(f"原始 {len(items)} 項都有去向，{sum(state(i, known) == 'done' for i in items)} 項已驗收。"
          f"驗收條件 {len(clauses)} 句，{sum(map(proven, clauses))} 句有證據。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
