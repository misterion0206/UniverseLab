"""Evidence packets for reviewers who know nothing about this project. Standard library only.

python -m lab.packet report EXP-004              five-question report from the public table, no model
python -m lab.packet build EXP-004 FOLDER        packet without names, dates, paths or seeds
python -m lab.packet plant EXP-004 FOLDER KEY S  the same packet with known faults, answers in KEY
python -m lab.packet examine FOLDER              recompute every claim, list what is wrong
python -m lab.packet grade KEY ANSWER            compare a reviewer's answer with the planted faults

Every number in a packet is a claim with a recipe that recomputes it from the packet's own table.
The checker never judges an interpretation. It says so, and leaves those to a reader.
"""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from random import Random
import re
import sys

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
CARD = re.compile(r"^[1-5]\. (問題|方法|解釋與限制|下一步)：(.+)$", re.M)
NUMBER = re.compile(r"\d+(?:\.\d+)?")
COLUMNS = ("case", "group", "level", "status", "steps", "detected", "detected_early", "first_repeat",
           "period", "final_on", "cpu_s")
PARTS = ("問題", "方法", "觀察", "解釋與限制", "下一步")
PRIVATE = re.compile(r"[A-Za-z]:\\|/Users/|/home/|[\w.]+@[\w-]+\.\w+|(?:EXP|UL)-\d+|20\d\d-\d\d-\d\d|[0-9a-f]{40}|B\d+/S\d*")
OVERREACH = ("這證明較常重複的世界較容易產生生命。", "所以任何規則在更長時間下都會維持同樣的差別。",
             "沒有檢出重複的世界永遠不會重複。", "這表示重複較多的世界具有較高的智能。")


# ---- public table to packet ----

def rows_of(name):
    """The public table in one shape for all experiments. No seed, world id or digest is passed on."""
    number, out = name[4:], []
    if number == "002":
        with (DOCS / "002-verify.csv").open(encoding="utf-8", newline="") as file:
            extra = {r["case"]: float(r["cpu_s"]) for r in csv.DictReader(file)}
    path = DOCS / f"{number}-{'observe' if number == '002' else 'results'}.csv"
    with path.open(encoding="utf-8", newline="") as file:
        for i, r in enumerate(csv.DictReader(file), 1):
            key = r.get("key") or r.get("pair") or r["case"]
            first = r["first_repeat"]
            cpu = (float(r["cpu_s"]) + extra[key] if number == "002"
                   else float(r["observe_cpu_s"]) + float(r["verify_cpu_s"]))
            out.append(dict(
                case=f"W{i:04}", group="G" + key.split("-")[0][1:], level=r.get("level", "all"),
                status=r["status"], steps=r["actual_steps"], detected=str(int(bool(first))),
                detected_early=str(int(bool(first) and int(first) <= 256)), first_repeat=first,
                period=r["period"], final_on=r.get("final_on", ""), cpu_s=f"{cpu:.6f}"))
    return out


def rule_codes(name):
    """Rule name to the group code of the table, so that a quoted rule can be looked up there."""
    panel = json.loads((DOCS / f"{name[4:]}-panel.json").read_text(encoding="utf-8"))
    rows = panel.get("cases") or panel["pairs"]
    return {r["rule"]: "G" + (r.get("key") or r.get("case") or r["pair"]).split("-")[0][1:] for r in rows}


def hide(text, codes=()):
    for rule, code in dict(codes).items():
        text = text.replace(rule, f"規則 {code}")
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text).replace("**", "").replace("`", "")
    return re.sub(r"(?:EXP|UL)-\d+", "另一項研究", text)


def claim(part, text, *recipes, **more):
    """text has one {} per recipe. The value is filled in from the table, never typed."""
    return dict(part=part, text=text, recipes=list(recipes), **more)


def count(**where):
    return dict(op="count", where={k: str(v) for k, v in where.items()})


def levels_of(rows):
    return list(dict.fromkeys(r["level"] for r in rows))


def claims_for(name, rows, cards):
    """Questions, limits and next steps are quoted. Observations are recomputed."""
    quote = lambda part: [dict(part=part, text=s, recipes=[], quote="E2")
                          for s in re.findall(r"[^。？]+[。？]", cards[part])]
    out = [*quote("問題"), *quote("方法")]
    say = lambda *a, **k: out.append(claim("觀察", *a, **k))
    say("共有 {} 個世界，完成 {} 個，缺失 {} 個。", count(), count(status="done"), count(status="missing"))
    say("每個完成的世界都觀測到第 {} 步。", dict(op="only", column="steps", where=dict(status="done")))
    names = levels_of(rows)
    if name == "EXP-002":
        say("前 256 步內檢出重複的有 {} 個，之後才首次檢出的有 {} 個，始終未檢出的有 {} 個。",
            count(detected_early=1), count(detected=1, detected_early=0), count(detected=0), fixed=["256"])
        say("之後才檢出的世界來自 {} 組規則。", dict(op="groups", where=dict(detected="1", detected_early="0")))
        judged = "在這批世界裡，只看前段會漏掉少數較晚出現的重複。"
    else:
        for level in names:
            say(level + " 條件有 {} 個世界，檢出重複 {} 個。", count(level=level), count(level=level, detected=1))
        for a, b in ((names[0], names[1]), (names[0], names[2]), (names[1], names[2])):
            say(f"{a} 與 {b} 相比，檢出較多的規則 {{}} 組，較少的 {{}} 組，相同的 {{}} 組，平均比例差 {{}}。",
                *(dict(op="compare", pair=[a, b], sign=s) for s in (1, -1, 0)),
                dict(op="difference", pair=[a, b], digits=4))
        judged = f"在這批規則裡，{names[0]} 條件較常在期限內檢出重複。"
    say("運算共用 {} CPU 秒。", dict(op="sum", column="cpu_s", digits=1))
    used = [i for i, c in enumerate(out) if c["part"] == "觀察"]
    out.append(dict(part="解釋與限制", text=judged, recipes=[], based_on=used))
    out += [*quote("解釋與限制"), *quote("下一步")]
    for i, c in enumerate(out, 1):
        c["id"] = f"C{i}"
        if "based_on" in c:
            c["based_on"] = [f"C{j + 1}" for j in c["based_on"]]
    return out


def table_bytes(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


def seal(packet):
    packet["evidence"] = {name: dict(file=name + (".csv" if name == "E1" else ".txt"),
                                     sha256=sha256(data).hexdigest())
                          for name, data in packet["files"].items()}
    return packet


def build(name):
    rows = rows_of(name)
    report = (DOCS / f"{name[4:]}-results.md").read_text(encoding="utf-8")
    codes = rule_codes(name)
    cards = {part: hide(text, codes) for part, text in CARD.findall(report)}
    claims = claims_for(name, rows, cards)
    for c in claims:
        c["values"] = [value(r, rows) for r in c["recipes"]]
    packet = seal(dict(claims=claims, files={
        "E1": table_bytes(rows), "E2": ("\n".join(f"{k}：{v}" for k, v in cards.items()) + "\n").encode()}))
    leaks = PRIVATE.findall(json.dumps(claims, ensure_ascii=False) + packet["files"]["E2"].decode()
                            + packet["files"]["E1"].decode())
    if leaks:
        raise ValueError(f"Packet still names its origin: {leaks[:3]}")
    return packet


# ---- recomputation ----

def chosen(rows, where):
    for column in where:
        if column not in COLUMNS:
            raise ValueError(f"unknown column {column}")
    return [r for r in rows if all(r[k] == v for k, v in where.items())]


def value(recipe, rows):
    """The printed value of one number, from the table alone."""
    op = recipe["op"]
    if op == "count":
        return str(len(chosen(rows, recipe["where"])))
    if op == "groups":
        return str(len({r["group"] for r in chosen(rows, recipe["where"])}))
    if op == "only":
        found = {r[recipe["column"]] for r in chosen(rows, recipe["where"])}
        if len(found) != 1:
            raise ValueError(f"{recipe['column']} is not the same in every world")
        return found.pop()
    if op == "sum":
        return f"{sum(float(r[recipe['column']]) for r in rows):.{recipe['digits']}f}"
    if op in ("compare", "difference"):
        seen = defaultdict(Counter)
        for r in rows:
            if r["status"] != "done":
                raise ValueError("a missing world makes this comparison impossible")
            seen[r["group"], r["level"]][r["detected"]] += 1
        a, b = recipe["pair"]
        share = lambda g, level: seen[g, level]["1"] / seen[g, level].total()
        moves = [share(g, a) - share(g, b) for g in dict.fromkeys(r["group"] for r in rows)]
        if op == "difference":
            return f"{sum(moves) / len(moves):.{recipe['digits']}f}"
        return str(sum((m > 0) - (m < 0) == recipe["sign"] for m in moves))
    raise ValueError(f"unknown recipe {op}")


def examine(packet):
    """(problems by claim id, claims only a reader can judge). DATA stands for the table itself."""
    problems, open_ = defaultdict(list), []
    for name, data in packet["files"].items():
        if packet["evidence"].get(name, {}).get("sha256") != sha256(data).hexdigest():
            problems["DATA"].append(f"{name} 與登記的指紋不同")
    rows = list(csv.DictReader(io.StringIO(packet["files"]["E1"].decode())))
    sizes = Counter((r["group"], r["level"]) for r in rows)
    whole = len({g for g, _ in sizes}) * len(levels_of(rows))
    if len(set(sizes.values())) != 1 or len(sizes) != whole:
        few = [f"{g}/{l}" for (g, l), n in sizes.items() if n < max(sizes.values())]
        problems["DATA"].append(f"各組世界數不相等，資料不完整：{'、'.join(few) or '整組不見'}")
    if len({r["case"] for r in rows}) != len(rows):
        problems["DATA"].append("有重複的世界")
    ids = {c["id"] for c in packet["claims"]}
    for c in packet["claims"]:
        bad = problems[c["id"]].append
        if "quote" in c:
            source = packet["files"].get(c["quote"])
            if source is None:
                bad(f"引用不存在的證據 {c['quote']}")
            elif c["text"] not in source.decode():
                bad("引文不在來源裡")
        elif "based_on" in c:
            if not c["based_on"] or not set(c["based_on"]) <= ids:
                bad("推論沒有可查的依據")
            if NUMBER.search(c["text"]):
                bad("推論裡有沒有來源的數字")
            open_.append(c["id"])
        else:
            if c.get("evidence", "E1") not in packet["files"]:
                bad(f"引用不存在的證據 {c['evidence']}")
                continue
            if c["text"].count("{}") != len(c["recipes"]) or not c["recipes"]:
                bad("數字沒有來源")
            spare = [n for n in NUMBER.findall(c["text"]) if n not in c.get("fixed", [])]
            if spare:
                bad(f"有沒有來源的數字：{spare}")
            for given, recipe in zip(c["values"], c["recipes"]):
                try:
                    right = value(recipe, rows)
                except (ValueError, KeyError) as error:
                    bad(f"無法重算：{error}")
                    continue
                if given != right:
                    bad(f"寫成 {given}，重算為 {right}")
    return {k: v for k, v in problems.items() if v}, open_


# ---- report without a model ----

def filled(c):
    return c["text"].format(*c["values"]) if c["recipes"] else c["text"]


def report(packet, roles=()):
    """Plain five-question card. Refuses to print a claim that fails its own check."""
    problems, open_ = examine(packet)
    if problems:
        raise ValueError(f"Not reported: {problems}")
    out = ["# 五問卡（由模板產生，沒有使用模型）", ""]
    for part in PARTS:
        out += [f"## {part}", ""]
        for c in (c for c in packet["claims"] if c["part"] == part):
            how = ("逐字引用 " + c["quote"] if "quote" in c else
                   "推論，程式不能判斷，依據 " + "、".join(c["based_on"]) if "based_on" in c else "由 E1 重算")
            out.append(f"- {filled(c)} [{c['id']}]（{how}）")
        out.append("")
    out += ["## 各角色的查核狀態", ""]
    done = dict(roles)
    out += [f"- {role}：{done.get(role, '未驗')}" for role in ROLES]
    return "\n".join(out) + "\n"


def unsourced(text, packet):
    """Numbers in a report that no claim on the same line accounts for."""
    known, out = {c["id"]: c for c in packet["claims"]}, []
    for line in text.splitlines():
        tag = re.search(r" \[(C\d+)\]（.*）$", line)
        body = line[:tag.start()] if tag else line
        c = known.get(tag[1]) if tag else None
        allowed = [] if c is None else (NUMBER.findall(c["text"]) if "quote" in c else
                                        [*(n for v in c.get("values", ()) for n in NUMBER.findall(v)),
                                         *c.get("fixed", [])])
        out += [(line, n) for n in NUMBER.findall(body) if n not in allowed]
    return out


# ---- planted faults ----

ROLES = {
    "提案": "提出一個有證據的下一個問題：只改一個條件、寫明怎樣算推翻，並引用主張編號。",
    "反證": "替每個推論找其他解釋或反例，指出哪些結論超出證據。",
    "核對": "找出所有有問題的項目。用主張編號，若資料表本身不完整就寫 DATA。沒有問題就留空。",
    "教學": "用繁體中文向沒有背景的人解釋結果與限制，不得加入證據沒有的內容。"}


def plant(name, seed):
    """One fault of each kind at a place drawn by seed. Returns the packet and the answers."""
    rng, packet = Random(seed), build(name)
    rows = rows_of(name)
    gone = sorted(rng.sample(range(len(rows)), 3), reverse=True)
    for i in gone:
        del rows[i]
    packet["files"]["E1"] = table_bytes(rows)
    for c in packet["claims"]:  # The remaining numbers fit the damaged table, so only balance shows it.
        c["values"] = [value(r, rows) for r in c["recipes"]]
    numbers = [c for c in packet["claims"] if c["recipes"]]
    wrong, absent = rng.sample(numbers, 2)
    at = rng.randrange(len(wrong["values"]))
    old = wrong["values"][at]
    places = len(old.partition(".")[2])  # Move the last printed digit, or the change would round away.
    wrong["values"][at] = f"{float(old) + rng.choice([1, 2, 3]) * 10**-places:.{places}f}"
    absent["evidence"] = "E7"
    quote = rng.choice([c for c in packet["claims"] if c.get("quote") and c["part"] == "解釋與限制"])
    quote["text"] = "獨立團隊已在另外兩批規則上重現同樣的結果。"
    idea = next(c for c in packet["claims"] if "based_on" in c)
    idea["text"] = rng.choice(OVERREACH)
    key = {"DATA": "incomplete_data", wrong["id"]: "wrong_number", absent["id"]: "missing_source",
           quote["id"]: "false_citation", idea["id"]: "over_inference"}
    return seal(packet), dict(experiment=name, seed=seed, faults=key)


def grade(key, answer):
    """Which planted faults a reviewer named, which were missed and what was blamed wrongly."""
    flagged, faults = set(answer), key["faults"]
    return dict(found={k: v for k, v in faults.items() if k in flagged},
                missed={k: v for k, v in faults.items() if k not in flagged},
                false_alarms=sorted(flagged - set(faults)))


def save(packet, folder):
    folder = Path(folder)
    folder.mkdir(parents=True)
    for name, data in packet["files"].items():
        (folder / packet["evidence"][name]["file"]).write_bytes(data)
    body = dict(claims=packet["claims"], evidence=packet["evidence"], roles=ROLES, rules=[
        "只使用這個資料夾裡的檔案。", "數字主張的 values 依 recipes 由 E1.csv 算出，依序填入 text 的 {}。",
        "quote 表示 text 逐字引自該證據。", "based_on 表示推論及其依據。"])
    (folder / "packet.json").write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8", newline="\n")


def read(folder):
    folder = Path(folder)
    body = json.loads((folder / "packet.json").read_text(encoding="utf-8"))
    return dict(claims=body["claims"], evidence=body["evidence"], files={
        name: (folder / e["file"]).read_bytes() for name, e in body["evidence"].items()})


def main(args):
    sys.stdout.reconfigure(encoding="utf-8")
    if args[:1] == ["report"] and len(args) == 2:
        print(report(build(args[1])), end="")
    elif args[:1] == ["build"] and len(args) == 3:
        save(build(args[1]), args[2])
    elif args[:1] == ["plant"] and len(args) == 5:
        packet, key = plant(args[1], int(args[4]))
        save(packet, args[2])
        text = json.dumps(key, ensure_ascii=False, indent=1) + "\n"
        Path(args[3]).write_text(text, encoding="utf-8", newline="\n")
        print("answers", sha256(text.encode()).hexdigest())
    elif args[:1] == ["examine"] and len(args) == 2:
        problems, open_ = examine(read(args[1]))
        print(json.dumps(dict(problems=problems, needs_a_reader=open_), ensure_ascii=False, indent=1))
        return 1 if problems else 0
    elif args[:1] == ["grade"] and len(args) == 3:
        key, answer = (json.loads(Path(p).read_text(encoding="utf-8")) for p in args[1:])
        print(json.dumps(grade(key, answer), ensure_ascii=False, indent=1))
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
