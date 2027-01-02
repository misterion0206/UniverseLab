"""What is being studied, read from the committed documents and the task list.

Every text block names the file it came from. Numbers are parsed or counted from files, never
typed here. A question without a source is returned empty so the screen can say so.
"""
import csv
import json
from pathlib import Path
import re
import shutil
import tomllib

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse
import psutil

from . import batch, observatory

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ("看見什麼？", "數學如何描述？", "還有哪些解釋？", "如何推翻？", "下次驗證什麼？")
CARD = re.compile(r"^([1-5])\. (問題|方法|觀察|解釋與限制|下一步)：(.+)$", re.M)


def public_files():
    """The only files the observatory will hand out."""
    docs = ROOT / "docs"
    found = [*observatory.DOCS.glob("*"), *(observatory.DOCS / "candidates").glob("*.md"),
             *(docs / n for n in ("tasks.toml", "PROGRESS.md", "CONTINUITY.md", "METHODS.md"))]
    return {p.relative_to(observatory.DOCS).as_posix() if p.is_relative_to(observatory.DOCS)
            else p.name: p for p in found if p.is_file()}


def clean(text):
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return text.replace("**", "").replace("`", "").strip()


def read(path):
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def sections(text):
    parts = re.split(r"^## +(.+)$", text, flags=re.M)
    return list(zip(parts[1::2], parts[2::2]))


def block(source, heading, text):
    return dict(source=source, heading=heading, text=clean(text))


def pick(source, text, pattern):
    return [block(source, h, body) for h, body in sections(text) if re.search(pattern, h)]


def counted(number):
    """Counts taken row by row from the public table."""
    name, table = observatory.results(number)
    if not table:
        return None
    rows = list(table.values())
    done = [r for r in rows if r.get("status") == "done"]
    levels = {}
    for row in done:
        if "first_repeat" in row:
            level = levels.setdefault(row.get("level") or "全部", [0, 0])
            level[0] += bool(row["first_repeat"])
            level[1] += 1
    cpu = [float(r[c]) for r in rows for c in ("cpu_s", "observe_cpu_s", "verify_cpu_s")
           if r.get(c)]
    return dict(source=name, cases=len(rows), done=len(done), missing=len(rows) - len(done),
                cpu_s=round(sum(cpu), 2) if cpu else None,
                levels=[dict(level=k, detected=a, done=b) for k, (a, b) in levels.items()])


def verdicts(value, path=""):
    if isinstance(value, dict):
        if isinstance(value.get("verdict"), str):
            yield dict(name=path or "判定", verdict=value["verdict"])
        for key, child in value.items():
            yield from verdicts(child, f"{path}.{key}" if path else key)


def engines(number):
    try:
        rows, variants, _ = observatory.plan(number)
        spec = json.loads(variants(next(iter(rows.values())))[0][1].to_bytes())
        return dict(engine=spec.get("engine"), family=spec.get("family"))
    except (ValueError, StopIteration):
        return dict(engine=None, family=None)


def experiment(number):
    docs = observatory.DOCS
    design_name, results_name = f"{number}.md", f"{number}-results.md"
    design, report = read(docs / design_name), read(docs / results_name)
    title = re.search(r"^# +(.+)$", design or report, re.M)
    card = {m[2]: block(results_name, m[2], m[3]) for m in CARD.finditer(report)}
    falsify = pick(design_name, design, "否證|判定")
    answers = [[card.get("觀察")], [card.get("方法")] if card else [], [card.get("解釋與限制")],
               falsify, [card.get("下一步")]]
    verdict = re.search(r"^\*\*.+$", report, re.M)
    analysis = docs / f"{number}-analysis.json"
    try:
        judged = list(verdicts(json.loads(read(analysis)))) if analysis.is_file() else []
    except ValueError:
        judged = []
    return dict(
        id=f"EXP-{number}", title=clean(title[1]) if title else None,
        status="published" if report else "unpublished",
        design=design_name if design else None, report=results_name if report else None,
        files=sorted(n for n in public_files() if n.startswith(number)),
        hypothesis=pick(design_name, design, "問題|假說"),
        questions=[dict(question=q, answers=[a for a in found if a])
                   for q, found in zip(QUESTIONS, answers)],
        known=[block(results_name, "結論", verdict[0])] if verdict
        else [card["觀察"]] if "觀察" in card else [],
        unknown=pick(results_name, report, "限制"),
        counterexample=pick(results_name, report, "反例|不符"),
        verdicts=dict(source=analysis.name, items=judged) if judged else None,
        counts=counted(number), **engines(number))


def example_card():
    """The written example card of the first study."""
    text = read(ROOT / "docs/CONTINUITY.md")
    return [dict(question=q, text=clean(m[1]), source="CONTINUITY.md") for q in QUESTIONS
            if (m := re.search(rf"^\| {q} \| (.+?) \|$", text, re.M))]


def work():
    tasks = tomllib.loads(read(ROOT / "docs/tasks.toml")).get("task", [])
    status = {t["id"]: t["status"] for t in tasks}
    ready = [t for t in tasks if t["status"] == "planned"
             and all(status.get(n) == "done" for n in t["depends"])]
    brief = lambda rows: [{k: t.get(k, "") for k in ("id", "title", "question", "next", "result")}
                          for t in rows]
    handoff = sections(read(ROOT / "docs/PROGRESS.md"))
    last = None
    if handoff:
        heading, body = handoff[-1]
        following = re.search(r"^- 下一步：(.+)$", body, re.M)
        last = block("PROGRESS.md", heading, following[1] if following else body)
    return dict(source="tasks.toml", total=len(tasks),
                done=sum(t["status"] == "done" for t in tasks),
                active=brief([t for t in tasks if t["status"] == "active"]),
                blocked=brief([t for t in tasks if t["status"] == "blocked"]),
                ready=brief(ready), handoff=last)


def candidates():
    out = []
    for path in sorted((observatory.DOCS / "candidates").glob("*.md")):
        text = read(path)
        title = re.search(r"^# +(.+)$", text, re.M)
        note = re.search(r"^> +(.+)$", text, re.M)
        out.append(dict(source=f"candidates/{path.name}", heading=clean(title[1]) if title else path.stem,
                        text=clean(note[1]) if note else ""))
    return out


def jobs():
    """Research programs of this project that are running now. Only module and phase are shown."""
    out = []
    for process in psutil.process_iter():
        try:
            line = process.cmdline()
            if "-m" not in line:
                continue
            at = line.index("-m") + 1
            module = line[at] if at < len(line) else ""
            if module != "lab" and not module.startswith("lab."):
                continue
            out.append(dict(
                pid=process.pid, module=module,
                phase=next((a for a in line[at + 1:] if a in ("observe", "verify", "calibrate")), None),
                observer="--observer-only" in line,
                cpu_s=round(sum(process.cpu_times()[:2]), 1), rss=process.memory_info().rss))
        except (psutil.Error, OSError):
            continue
    return out


def build(root, roots):
    router = APIRouter(prefix="/api/history")

    @router.get("/research")
    def research():
        return dict(experiments=[experiment(n) for n in observatory.numbers()],
                    example=example_card(), candidates=candidates(), work=work())

    @router.get("/file", response_class=PlainTextResponse)
    def file(name: str):
        path = public_files().get(name)
        if path is None:
            raise HTTPException(404, "Not a public file")
        return path.read_text(encoding="utf-8", errors="replace")

    @router.get("/resources")
    def resources():
        data = root()
        memory = psutil.virtual_memory()
        disk = shutil.disk_usage(data if data.is_dir() else ROOT)
        paused, ledgers = [], []
        for number in observatory.numbers():
            path = observatory.ledger_path(roots, number)
            if path is None:
                continue
            ledgers.append(dict(id=f"EXP-{number}", size=path.stat().st_size,
                                **observatory.progress(roots, number)))
            if (path.parent / "pause").exists():
                paused.append(f"EXP-{number}")
        return dict(cpu_percent=psutil.cpu_percent(interval=0.2), memory_free=memory.available,
                    memory_total=memory.total, disk_free=disk.free, disk_total=disk.total,
                    yields_to=batch.pressure(data if data.is_dir() else ROOT),
                    processes=jobs(), ledgers=ledgers, paused=paused,
                    stop_requested=(data / ".stop").exists())

    return router
