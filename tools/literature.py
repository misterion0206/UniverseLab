"""Claims, their nearest literature, and every correction. Standard library only, never online.

python tools/literature.py             check the index and print a summary
python tools/literature.py C-006       one claim, its evidence, nearest papers and older versions

Three questions are kept apart: does the evidence still stand (state), had this machine seen it
before (local), and what does the literature say (standing). None is inferred from another.
"""
from pathlib import Path
import re
import sys
import tomllib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.memory_check import squeeze

ROOT = Path(__file__).resolve().parents[1]
FILE = "docs/literature/index.toml"
STATES = dict(current="現行", corrected="已更正", withdrawn="已撤回")
LOCAL = dict(seen="本機見過", unseen="本機未見", unchecked="未查本機")
STANDING = dict(unsearched="還沒查文獻", known="已知現象", variant="已知方向的變體",
                not_found="檢索未見，不代表原創", original="原創")
READ = ("full", "abstract", "cited")
FIELDS = dict(
    search={"id", "asked", "mode", "query", "hit"},
    source={"id", "title", "authors", "dated", "url", "read", "via", "says"},
    claim={"id", "about", "state", "text", "source", "evidence", "rests_on", "replaces", "reason",
           "reason_source", "local", "local_how", "standing", "searches", "near"})
BOAST = re.compile(r"首創|首次發現|前所未見|史無前例|從未有人|(?<!提出)原創(?:發現|成果|貢獻)")


def load(root=ROOT):
    return tomllib.loads((root / FILE).read_text(encoding="utf-8"))


def standing_error(claim, sources):
    """Why the literature label is not earned, or None. Silence is never originality."""
    near, kind = claim["near"], claim["standing"]
    if kind not in STANDING:
        return "unknown standing"
    if kind == "unsearched":
        return "an unsearched claim lists searches or papers" if near or claim["searches"] else None
    if not claim["searches"]:
        return "no search is recorded"
    if kind in ("known", "variant") and not near:
        return "no paper is named"
    if kind == "original":
        full = [n for n in near if sources[n["source"]]["read"] == "full"]
        if len(claim["searches"]) < 3 or len(full) < 2:
            return "originality needs three searches and two papers read in full"
    return None


def check(index, root=ROOT, notes=None, pages=None):
    for kind, fields in FIELDS.items():
        rows = index[kind]
        if len({r.get("id") for r in rows}) != len(rows):
            raise ValueError(f"{kind}: ids must be unique")
        for r in rows:
            if set(r) != fields:
                raise ValueError(f"{r.get('id')}: wrong fields {sorted(set(r) ^ fields)}")
    searches = {s["id"] for s in index["search"]}
    sources = {s["id"]: s for s in index["source"]}
    claims = {c["id"]: c for c in index["claim"]}
    for s in sources.values():
        if s["read"] not in READ or not re.match(r"\d{4}", s["dated"]) or not s["url"].startswith("https://"):
            raise ValueError(f"{s['id']}: needs a date, a link and how much was read")
        if (s["read"] == "cited") != bool(s["via"]) or s["via"] and s["via"] not in sources:
            raise ValueError(f"{s['id']}: say which listed paper cites it, only if it was not read itself")
    replaced = [c["replaces"] for c in claims.values() if c["replaces"]]
    for name, c in claims.items():
        def refuse(why):
            raise ValueError(f"{name}: {why}")
        if c["state"] not in STATES or c["local"] not in LOCAL or not c["local_how"].strip():
            refuse("unknown state or local history")
        for path in [c["source"], c["reason_source"], *c["evidence"]]:
            if path and (".." in path or not path.startswith("docs/") or not (root / path).is_file()):
                refuse(f"{path} is not a public file")
        if not c["evidence"]:
            refuse("no evidence")
        for text, source in ((c["text"], c["source"]), (c["reason"], c["reason_source"])):
            if bool(text) != bool(source):
                refuse("a quote needs its page")
            if text and (len(squeeze(text)) < 6 or squeeze(text) not in squeeze((root / source).read_text(encoding="utf-8"))):
                refuse(f"not a verbatim quote of {source}")
        if bool(c["reason"]) != bool(c["replaces"] or c["state"] == "withdrawn"):
            refuse("a correction or withdrawal, and nothing else, states its reason")
        if c["replaces"] and claims.get(c["replaces"], {}).get("state") != "corrected":
            refuse("the older version must stay listed as corrected")
        if replaced.count(name) != (c["state"] == "corrected"):
            refuse("a corrected claim has exactly one newer version")
        if set(c["searches"]) - searches or {n["source"] for n in c["near"]} - set(sources):
            refuse("unknown search or paper")
        if any(set(n) != {"source", "relation", "differs"} or not n["differs"].strip() for n in c["near"]):
            refuse("say how each paper differs")
        for base in c["rests_on"]:
            if base not in claims:
                refuse(f"{base} is not listed")
            if c["state"] == "current" and claims[base]["state"] != "current":
                refuse(f"rests on {base}, which is {claims[base]['state']}")
        if why := standing_error(c, sources):
            refuse(why)
    dead = [(n, squeeze(c["text"])) for n, c in claims.items() if c["state"] != "current"]
    for note in notes or ():
        for name, text in dead:
            if note["state"] == "current" and text in squeeze(note["text"]):
                raise ValueError(f"{note['id']}: the research memory still presents {name} as current")
    earned = any(c["standing"] == "original" for c in claims.values())
    for path, text in (pages or {}).items():
        if (found := BOAST.search(text)) and not earned:
            raise ValueError(f"{path}: says {found[0]} but no claim has earned it")
    return claims


def cite(index, name):
    """The only way to use a claim as evidence. Older and withdrawn versions are refused."""
    claim = next((c for c in index["claim"] if c["id"] == name), None)
    if claim is None:
        raise ValueError(f"{name} is not listed")
    if claim["state"] == "corrected":
        newer = next(c["id"] for c in index["claim"] if c["replaces"] == name)
        raise ValueError(f"{name} was corrected, see {newer}")
    if claim["state"] == "withdrawn":
        raise ValueError(f"{name} was withdrawn: {claim['reason']}")
    for base in claim["rests_on"]:
        cite(index, base)
    return claim


def history(index, name):
    """This claim and every older version, newest first."""
    claims, found = {c["id"]: c for c in index["claim"]}, []
    while name:
        found.append(claims[name])
        name = claims[name]["replaces"]
    return found


def show(index, name):
    sources, lines = {s["id"]: s for s in index["source"]}, []
    for c in history(index, name):
        lines += [f"{c['id']}（{STATES[c['state']]}，{c['about']}）{c['text']}", f"  出處 {c['source']}",
                  "  證據 " + "、".join(c["evidence"]), f"  {LOCAL[c['local']]}：{c['local_how']}",
                  f"  文獻：{STANDING[c['standing']]}"]
        if c["reason"]:
            lines.append(f"  {'撤回' if c['state'] == 'withdrawn' else '更正'}原因：{c['reason']}（{c['reason_source']}）")
        for n in c["near"]:
            s = sources[n["source"]]
            lines += [f"  · {s['authors']}，{s['dated']}，{s['title']}（{n['relation']}，讀過：{s['read']}）{s['url']}",
                      f"    差異：{n['differs']}"]
    return "\n".join(lines)


def main(arguments):
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        index = load()
        notes = tomllib.loads((ROOT / "docs/memory/notes.toml").read_text(encoding="utf-8"))["note"]
        pages = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
                 for p in [*ROOT.glob("README*.md"), *(ROOT / "docs").rglob("*.md")]
                 if "literature" not in p.parts}
        claims = check(index, notes=notes, pages=pages)
        if arguments:
            print(show(index, arguments[0]))
            return 0
    except (ValueError, KeyError, OSError) as error:
        print(f"Literature check failed: {error}", file=sys.stderr)
        return 1
    print(f"{len(claims)} 則主張，{len(index['source'])} 篇文獻，{len(index['search'])} 次檢索")
    for c in claims.values():
        print(f"{c['id']:7} {STATES[c['state']]}  {LOCAL[c['local']]}  {STANDING[c['standing']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
