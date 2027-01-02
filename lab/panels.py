"""Rules kept apart from every choice, and the record of who opened them.

A rule belongs to one side for ever: open, or one of six held-out panels. The side depends only on
the rule, so no result can move it. A panel is opened once, for a committed design, and is retired
from that moment. Rules of published studies are exposed and never count as unseen.

python -m lab.panels      sizes, exposed rules and panels that are still sealed
"""
from collections import defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib

from . import world_controls

ROOT = Path(__file__).resolve().parents[1]
RECORD = "docs/panels/access.toml"
PANELS = tuple(f"P{n}" for n in range(1, 7))
SHARE = 5                 # Percent of all rule families in each held-out panel. The rest is open.
RULE = re.compile(r"(?<![\w:])((?:3D:|G:)?B[0-9,]*/S[0-9,]*)")
FIELD_CELL = 500          # Feed and kill within half a thousandth are one family.


def family(rule):
    """One name for rules that must stay together.

    A rule and its twin with on and off exchanged give mirrored histories on regular networks.
    The same counts on a 2D grid and on a graph are one law, so the G: mark is dropped. Names only
    compare the written rule: two rules of different families can still give the same history when
    the counts that set them apart never occur.
    A field is given as (feed, kill) in millionths.
    """
    if not isinstance(rule, str):
        feed, kill = rule
        return f"field:{int(feed) // FIELD_CELL},{int(kill) // FIELD_CELL}"
    solid = rule.startswith("3D:")
    most, text = (26, rule[3:]) if solid else (8, rule.removeprefix("G:"))
    parts = re.fullmatch(r"B([0-9,]*)/S([0-9,]*)", text)
    if not parts:
        raise ValueError(f"Unknown rule form: {rule}")
    wide = solid or rule.startswith("G:")
    born, stay = ({int(n) for n in (p.split(",") if wide else p) if n} for p in parts.groups())
    if rule.startswith("G:") and max(born | stay, default=0) > most:      # Possible on a graph only.
        return f"G:{','.join(map(str, sorted(born)))}/{','.join(map(str, sorted(stay)))}"
    if any(n > most for n in born | stay):
        raise ValueError(f"Count out of range: {rule}")
    every = range(most + 1)
    twin = ({most - n for n in every if n not in stay}, {most - n for n in every if n not in born})
    names = [",".join(map(str, sorted(b))) + "/" + ",".join(map(str, sorted(s))) for b, s in ((born, stay), twin)]
    return ("3D:" if solid else "8:") + min(names)


def side(rule):
    place = int(sha256(f"UL-046 v1 {family(rule)}".encode()).hexdigest(), 16) % 100
    return PANELS[place // SHARE] if place < SHARE * len(PANELS) else "open"


def _rules(value):
    if isinstance(value, dict):
        if isinstance(value.get("rule"), str):
            yield value["rule"]
        if "feed" in value and "kill" in value:
            yield value["feed"], value["kill"]
        value = value.values()
    elif not isinstance(value, list):
        return
    for v in value:
        yield from _rules(v)


@lru_cache(maxsize=1)
def exposed():
    """Families of every rule in a published panel, calibration, legacy record or descriptor trial,
    and of every rule written out in the programs, tests and documents.

    The set grows with the project, so a draw of unseen rules can only be repeated at its commit.
    The drawn table itself is the record.
    """
    found = {family(r) for r in (*world_controls.ACTIVE, *world_controls.drawn(100))}
    for folder, kind in (("lab", "*.py"), ("tests", "*.py"), ("reference", "*.py"), ("docs", "*.md")):
        for path in (ROOT / folder).rglob(kind):
            for text in RULE.findall(path.read_text(encoding="utf-8")):
                try:
                    found.add(family(text))
                except ValueError:
                    pass                   # An example of a rule that is refused.
    with open(ROOT / "reference/universe_observations.csv", encoding="utf-8", newline="") as file:
        found |= {family(row["rule"]) for row in csv.DictReader(file) if re.fullmatch(r"B\d*/S\d*", row["rule"])}
    for path in sorted((ROOT / "docs/experiments").glob("*.json")):
        if re.fullmatch(r"\d{3}-(panel|calibration)\.json|field-calibration\.json", path.name):
            found |= {family(r) for r in _rules(json.loads(path.read_text(encoding="utf-8")))}
    return frozenset(found)


def opened(root=ROOT):
    path = root / RECORD
    return tomllib.loads(path.read_text(encoding="utf-8")).get("opening", []) if path.is_file() else []


def sealed(root=ROOT):
    """Panels never opened, now or anywhere in the history. Deleting the record unseals nothing."""
    log = subprocess.run(["git", "log", "-p", "--format=", "--", RECORD], cwd=root, capture_output=True, text=True,
                         encoding="utf-8")
    used = {o["panel"] for o in opened(root)} | set(re.findall(r'^\+panel = "(P\d+)"', log.stdout or "", re.M))
    return [p for p in PANELS if p not in used]


def for_choice(rules):
    """What a selector, a model in training or a tuning run may use. Refuses the whole list otherwise."""
    rules = list(rules)
    held = [r for r in rules if side(r) != "open"]
    if held:
        raise PermissionError(f"{len(held)} held-out rules, first {held[0]}")
    return rules


def unseen(rules, panel):
    """The rules of one panel that no published study has used."""
    return [r for r in rules if side(r) == panel and family(r) not in exposed()]


def open_panel(panel, task, design, root=ROOT):
    """Open a panel once. Its design page must name it and already be committed exactly as it stands."""
    lock = root / (RECORD + ".lock")
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        raise PermissionError("Another opening is under way") from None
    try:
        if panel not in sealed(root):
            raise PermissionError(f"{panel} was opened before and cannot be a blind test again")
        page = (root / design).read_bytes().replace(b"\r\n", b"\n")
        text = page.decode("utf-8")
        if not (design.startswith("docs/") and ".." not in design and panel in text and re.fullmatch(r"UL-\d{3}", task)
                and task in text):
            raise PermissionError(f"{design} is not a design that names {panel} and {task}")
        shown = subprocess.run(["git", "show", f"HEAD:{design}"], cwd=root, capture_output=True)
        if shown.returncode or shown.stdout.replace(b"\r\n", b"\n") != page:
            raise PermissionError(f"Commit {design} before opening a panel")
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        with open(root / RECORD, "a", encoding="utf-8", newline="\n") as file:
            file.write(f'\n[[opening]]\npanel = "{panel}"\ntask = "{task}"\ndesign = {json.dumps(design)}\n'
                       f'sha256 = "{sha256(page).hexdigest()}"\ncommit = "{head}"\n')
    finally:
        lock.unlink()
    return panel


def audit(pool, group, total, rng):
    """Random looks that no score can prevent: [(item, chance of being drawn)].

    Every group gets an equal number of looks, or all of its items when it has fewer. The chance is
    looks / items of that group, which is not the share of the budget.
    """
    groups = defaultdict(list)
    for item in pool:
        groups[group(item)].append(item)
    if total < len(groups):
        raise ValueError("At least one look per group is needed")
    looks, left = dict.fromkeys(groups, 0), total
    while left and any(looks[g] < len(v) for g, v in groups.items()):
        for g in sorted(groups, key=str):
            if left and looks[g] < len(groups[g]):
                looks[g] += 1
                left -= 1
    return [(item, looks[g] / len(groups[g])) for g in sorted(groups, key=str)
            for item in rng.sample(groups[g], looks[g])]


if __name__ == "__main__":
    print(f"已曝光的規則族 {len(exposed())} 個。仍封存的面板：{'、'.join(sealed())}")
    for o in opened():
        print(f"{o['panel']} 已由 {o['task']} 開啟並退役：{o['design']} @ {o['commit'][:7]}")
