"""Check the structured research memory. Standard library only, no writes.

python tools/memory_check.py

Every note is a verbatim quote from a committed public file, filed under exactly one kind, so a
guess can never be stored as a fact. Blind-test answers are refused by file name.
"""
from collections import Counter
from pathlib import Path
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
FILE = "docs/memory/notes.toml"
KINDS = dict(fact="已觀察事實", data="可重算數據", hypothesis="假說", explanation="解釋", support="支持證據",
             counterexample="反例", open="未解問題", rejected="被否決的方向", cost="研究成本", knowledge="可用知識")
STATES = ("current", "superseded", "posthoc", "unrun")
STUDY = {"id", "names", "state", "family", "factor", "levels", "size", "steps", "density", "rules",
         "seeds", "source"}
NOTE = {"id", "about", "kind", "state", "text", "source"}
BLIND = re.compile(r"blind|holdout|answer", re.I)


def load(root=ROOT):
    return tomllib.loads((root / FILE).read_text(encoding="utf-8"))


def squeeze(text):
    """Quotes may leave out links, emphasis and line breaks, and nothing else."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"[\s*`|]+", "", text)


def check(memory, root=ROOT, read=None):
    read = read or (lambda name: (root / name).read_text(encoding="utf-8"))
    studies, notes, texts = memory["study"], memory["note"], {}
    known = {s["id"] for s in studies}
    if len(known) != len(studies) or len({n["id"] for n in notes}) != len(notes):
        raise ValueError("Ids must be unique")
    for s in studies:
        if set(s) != STUDY:
            raise ValueError(f"{s.get('id')}: wrong fields {sorted(set(s) ^ STUDY)}")
    for n in notes:
        name = n.get("id")
        if set(n) != NOTE:
            raise ValueError(f"{name}: wrong fields {sorted(set(n) ^ NOTE)}")
        if n["kind"] not in KINDS or n["state"] not in STATES or n["about"] not in known:
            raise ValueError(f"{name}: unknown kind, state or study")
        source = n["source"]
        if BLIND.search(source) or ".." in source or not source.startswith(("docs/", "reference/", "README")):
            raise ValueError(f"{name}: {source} may not enter the memory")
        if source not in texts:
            texts[source] = squeeze(read(source))
        if len(squeeze(n["text"])) < 6 or squeeze(n["text"]) not in texts[source]:
            raise ValueError(f"{name}: not a verbatim quote of {source}")
    return Counter(n["kind"] for n in notes)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        memory = load()
        found = check(memory)
    except (ValueError, KeyError, OSError) as error:
        print(f"Memory check failed: {error}", file=sys.stderr)
        return 1
    print(f"{len(memory['study'])} 項研究，{sum(found.values())} 則筆記："
          + "、".join(f"{label} {found[kind]}" for kind, label in KINDS.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
