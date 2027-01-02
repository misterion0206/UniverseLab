"""Ask the research memory. Standard library only, no model and no network.

python -m lab.memory ask "question"        notes that may answer it, or unknown
python -m lab.memory test [dev|test]       compare with word overlap and chance on fixed questions

python -m lab.memory look STUDY KIND       every note of one kind about one study, or unknown

A note keeps its kind: an explanation is never returned as a fact. Every answer names its source.
"look" can say unknown with certainty, because it reads fixed fields. "ask" cannot: word matching does
not show whether a note answers a question, so it returns candidates, and says unknown only when the
question holds a number that is nowhere in the memory or when nothing matches at all.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import comb, log
from pathlib import Path
from random import Random
import re
import sys
import tomllib
import unicodedata

from tools import memory_check

ROOT = Path(__file__).resolve().parents[1]
K1, B = 1.2, 0.6            # Usual BM25 settings. Notes are short, so length matters little.
WEIGHTS = dict(text=1.0, study=0.8)   # Chosen on the development questions.
NAMED, CUED = 1.5, 1.25     # Factor for a study named in the question, and for a kind it asks for.

# What the wording of a question says about the kind of content it wants.
CUES = dict(
    cost=r"成本|多久|花了|花費|耗|CPU|記憶體|空間|cost|how long|expens|budget",
    open=r"還沒|尚未|未解|不知道|沒有回答|待|unanswered|open question|unknown|not yet",
    rejected=r"放棄|否決|不採|推翻|撤回|捨棄|更正|錯在|改掉|reject|abandon|withdr|dropped|given up",
    hypothesis=r"預測|假說|假設|預期|猜|predict|hypothes|expect",
    explanation=r"為什麼|為何|原因|怎麼解釋|解讀|意思|why|explain|reason|mean",
    counterexample=r"反例|例外|弱點|限制|分不出|沒有鑑別|不能證明|漏洞|counterexample|exception|weak|limit|fail",
    support=r"支持|證據|站得住|獨立重算|support|evidence|confirm",
    knowledge=r"應該|怎麼做|注意|原則|方法|規定|should|how do we|rule of|practice",
    data=r"多少|幾個|幾例|幾條|比例|平均|數字|how many|how much|number|fraction|rate")

# Words for the same thing. English questions reach Chinese notes only through this list.
SAME = """
density 密度 開啟率 稀疏 疏密|seed seeds 種子|rule rules 規則|size sizes 尺寸 大小|repeat repeats recurrence recur 重複 循環
period 週期|step steps 步|window horizon 窗口 期限|boundary border edge 邊界 接邊 環面|torus 環面|neighbour neighbor neighbours neighbors 鄰居
graph network 圖 網路|degree 度數 鄰居數|cluster clustering 群聚|rewired rewiring 重接 打散|lattice 格網 格子|field continuous 連續場 場
coarse 粗 塊|fine 細|grain 粗細 塊|structure pattern 結構|tolerance 容差|precision 精度 float32 float64|error 誤差
halving halved 減半|calibration calibrate 校準|control controls 對照|replay recompute recomputation 重演 重算|independent 獨立
missing 缺失|extinct extinction dead 全滅 熄滅 全空|static still 固定 不動|volume cube 3D 三維 立體|draft 草案 原稿|power 檢定力
sign 符號檢定|population 母體|late 晚發 較晚|memory 記憶體|time 時間|cost 成本|hash digest fingerprint 指紋 摘要|noise 雜訊
spread diffusion 擴散|life alive 生命|intelligence 智能 智慧|node nodes 節點|edges 邊 連線|average mean 平均|limit limits 限制
prediction predicted 預測|verdict 判定|difference 差 差值|increase 增加|decrease 減少|reviewer review 覆核"""
GROUPS = [set(part.split()) for part in SAME.replace("\n", "|").split("|") if part.strip()]


def plain(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("×", "x")
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def tokens(text):
    """Words and numbers whole, Chinese as single characters and pairs."""
    out = Counter()
    for part in re.findall(r"[a-z0-9][a-z0-9./-]*|[\u4e00-\u9fff]+", plain(text)):
        if part[0].isascii():
            out[part.strip("./-")] += 1
        else:
            out.update(part)
            out.update(part[i:i + 2] for i in range(len(part) - 1))
    return out


def widen(text):
    """Add the other names of a thing at reduced weight."""
    found, low = Counter({t: 1.0 for t in tokens(text)}), plain(text)
    words = set(re.findall(r"[a-z0-9]+", low))
    for group in GROUPS:
        if any(w in words if w.isascii() else w in low for w in map(str.casefold, group)):
            for other in group:
                for t in tokens(other):
                    found.setdefault(t, 0.5)
    return found


class Memory:
    def __init__(self, notes=None):
        data = notes or memory_check.load()
        memory_check.check(data)
        self.notes, self.studies = data["note"], {s["id"]: s for s in data["study"]}
        self.fields = []
        for n in self.notes:
            s = self.studies[n["about"]]
            self.fields.append(dict(
                text=tokens(n["text"]),
                study=tokens(" ".join([*s["names"], s["family"], s["factor"], *s["levels"]]))))
        seen = Counter(t for f in self.fields for t in set().union(*f.values()))
        total = len(self.notes)
        self.idf = {t: log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in seen.items()}
        self.length = sum(f["text"].total() for f in self.fields) / total
        self.held = set().union(*(numbers(n["text"]) for n in self.notes), *(
            numbers(" ".join([s["size"], s["steps"], s["density"], s["rules"], s["seeds"], *s["levels"]]))
            for s in self.studies.values()))

    def scores(self, question):
        asked, low = widen(question), plain(question)
        named = {k for k, s in self.studies.items()
                 if any(len(n) > 3 and plain(n) in low for n in (k, *s["names"]))}
        kinds = {k for k, cue in CUES.items() if re.search(cue, question, re.I)}
        out = []
        for note, field in zip(self.notes, self.fields):
            score = 0.0
            for t, weight in asked.items():
                if t not in self.idf:
                    continue
                n = sum(WEIGHTS[name] * (bag[t] if name == "text" else min(1, bag[t]))
                        for name, bag in field.items())
                norm = K1 * (1 - B + B * field["text"].total() / self.length)
                score += weight * self.idf[t] * n * (K1 + 1) / (n + norm)
            score *= (NAMED if note["about"] in named else 1) * (CUED if note["kind"] in kinds else 1)
            out.append(score)
        return out

    def ask(self, question, top=5):
        scores = self.scores(question)
        order = [i for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:top] if scores[i] > 0]
        strange = sorted(set(numbers(question)) - self.held)
        return dict(unknown=bool(strange) or not order, strange=strange,
                    notes=[dict(self.notes[i], label=memory_check.KINDS[self.notes[i]["kind"]],
                                score=round(scores[i], 2)) for i in order])

    def look(self, study, kind):
        """Exact. An empty answer means the memory holds nothing of this kind, and nothing else is offered."""
        wanted = [k for k, s in self.studies.items() if plain(study) in map(plain, (k, *s["names"]))]
        if len(wanted) != 1 or kind not in memory_check.KINDS:
            raise ValueError(f"Name one of {', '.join(self.studies)} and one of {', '.join(memory_check.KINDS)}")
        notes = [n for n in self.notes if n["about"] == wanted[0] and n["kind"] == kind]
        return dict(study=wanted[0], state=self.studies[wanted[0]]["state"], unknown=not notes, notes=notes)

    # ---- what it is compared with ----

    def by_words(self, question, top=5):
        """Plain overlap of words and character pairs. No weights, names, kinds or synonyms."""
        asked = {t for t in tokens(question) if len(t) > 1}
        shared = [len(asked & set(tokens(n["text"]))) for n in self.notes]
        return [self.notes[i]["id"] for i in sorted(range(len(shared)), key=lambda i: -shared[i])[:top]]

    def by_chance(self, question, top=5):
        rng = Random(int(sha256(question.encode()).hexdigest()[:8], 16))
        return [n["id"] for n in rng.sample(self.notes, top)]


# ---- has this been done before? ----

NUMBER = re.compile(r"\d+(?:\.\d+)?(?:/\d+)?")
FAMILIES = (("graph", r"圖|graph|network|節點"), ("field", r"連續|field|gray|反應擴散|濃度"),
            ("3D", r"3d|三維|立體|volume"), ("2D", r"2d|二維|網格|grid|平面"))
FACTORS = (("step size", r"步長|精度|precision|step size|time step|小步"),
           ("grain", r"塊|粗細|grain|coarse|patch"), ("wiring", r"連法|拓樸|拓撲|接法|topolog|wiring|arrangement|連接"),
           ("ending", r"終態|結局|擴散|ending"), ("density", r"密度|density|開啟率|開啟機率|開啟比例"),
           ("window", r"期限|窗口|觀測長度|horizon|window|觀測步數|多久"), ("size", r"尺寸|大小|size|格數"),
           ("rules", r"規則|rule"))


def pick(table, text):
    return next((name for name, cue in table if re.search(cue, plain(text))), "other:" + plain(text))


def numbers(text):
    """Numbers as values: 1/16 equals 6.25 %, 4,096 equals 4096, and 8x8x8 keeps its three sides."""
    out = Counter()
    for m in NUMBER.finditer(plain(text)):
        word, percent = m[0], plain(text)[m.end():m.end() + 2].strip().startswith("%")
        a, _, b = word.partition("/")
        if b and float(b):
            out[round(100 * float(a) / float(b), 2)] += 1
        else:
            for w in filter(None, (a, b)):   # 0/0 is a count, not a share.
                out[round(float(w), 2) if percent else float(w)] += 1
    return out


def conditions(study):
    levels = numbers(" ".join(study["levels"]))
    return dict(family=pick(FAMILIES, study["family"]), factor=pick(FACTORS, study["factor"]),
                levels=levels or len(study["levels"]), size=numbers(study["size"]),
                steps=numbers(study["steps"]), density=numbers(study["density"]),
                rules=numbers(study["rules"]), seeds=numbers(study["seeds"]))


def relate(proposal, studies):
    """("same" | "near" | "new", nearest study, the conditions that differ)."""
    mine, best = conditions(proposal), None
    for s in studies:
        other = conditions(s)
        differ = [k for k in mine if mine[k] != other[k]]
        if best is None or len(differ) < len(best[1]):
            best = s["id"], differ
    name, differ = best
    if not differ:
        return "same", name, differ
    near = "family" not in differ and ("factor" not in differ and len(differ) <= 4 or len(differ) <= 2)
    return ("near", name, differ) if near else ("new", "", differ)


# ---- fixed questions ----

def part(ident):
    """A third for development. The rest is opened once, after the program is frozen."""
    return "dev" if int(sha256(f"memory-1:{ident}".encode()).hexdigest(), 16) % 3 == 0 else "test"


def sign_p(better, worse):
    n = better + worse
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(better, worse), n + 1)) / 2**n) if n else 1.0


def evaluate(which, memory=None, folder=ROOT / "docs/memory"):
    memory = memory or Memory()
    load = lambda name, key: [r for r in tomllib.loads((folder / name).read_text(encoding="utf-8"))[key]
                              if part(r["id"]) == which]
    queries, proposals = load("queries.toml", "query"), load("proposals.toml", "proposal")
    answerable = [q for q in queries if q["expect"]]
    ways = dict(memory=lambda t: [n["id"] for n in memory.ask(t)["notes"]], words=memory.by_words,
                chance=memory.by_chance)
    found, rows = {name: {} for name in ways}, []
    for q in answerable:
        for name, way in ways.items():
            ranks = [i for i, ident in enumerate(way(q["text"]), 1) if ident in q["expect"]]
            found[name][q["id"]] = ranks[0] if ranks else None
    score = lambda name, k: sum(r is not None and r <= k for r in found[name].values()) / len(answerable)
    duel = Counter()
    for q in answerable:
        mine, other = (found[n][q["id"]] is not None and found[n][q["id"]] <= 3 for n in ("memory", "words"))
        duel["better" if mine > other else "worse" if mine < other else "equal"] += 1
    unsure = {q["id"]: memory.ask(q["text"])["unknown"] for q in queries}
    unknown = [q for q in queries if not q["expect"]]
    relations = defaultdict(Counter)
    for p in proposals:
        got, study, differ = relate(p, memory.studies.values())
        right = got == p["relation"] and (got == "new" or study == p["study"])
        relations[p["relation"]][got if right or got != p["relation"] else got + " wrong study"] += 1
        if not right:
            rows.append(dict(id=p["id"], expected=[p["relation"], p["study"]], got=[got, study], differ=differ))
    return dict(
        part=which, questions=len(answerable),
        hit={name: {k: round(score(name, k), 3) for k in (1, 3, 5)} for name in ways},
        against_words=dict(duel, sign_p=sign_p(duel["better"], duel["worse"])),
        by_type={kind: f"{sum(found['memory'][q['id']] is not None and found['memory'][q['id']] <= 3 for q in group)}"
                       f"/{len(group)}" for kind in ("paraphrase", "disambiguation")
                 for group in [[q for q in answerable if q["type"] == kind]]},
        unknown=dict(asked=len(unknown), said_unknown=sum(unsure[q["id"]] for q in unknown),
                     wrongly_unknown=sum(unsure[q["id"]] for q in answerable)),
        proposals={k: dict(v) for k, v in relations.items()}, proposal_errors=rows,
        missed=[q["id"] for q in answerable if not (found["memory"][q["id"]] or 9) <= 3])


def show(notes):
    for n in notes:
        print(f"[{memory_check.KINDS[n['kind']]}] {n['text']}（{n['about']}，{n['state']}，{n['source']}）")


def main(args):
    sys.stdout.reconfigure(encoding="utf-8")
    if args[:1] == ["ask"] and len(args) == 2:
        answer = Memory().ask(args[1])
        print("未知：" + (f"記憶裡沒有 {answer['strange']} 這個數字。" if answer["strange"] else "沒有相符的筆記。")
              + "以下只是最接近的筆記。" if answer["unknown"] else "候選筆記。程式不能判斷它們是否真的回答了問題：")
        show(answer["notes"])
    elif args[:1] == ["look"] and len(args) == 3:
        answer = Memory().look(*args[1:])
        print(f"{answer['study']}（{answer['state']}）：" + ("未知，沒有這一類筆記。" if answer["unknown"] else ""))
        show(answer["notes"])
    elif args[:1] == ["test"] and len(args) == 2 and args[1] in ("dev", "test"):
        print(json.dumps(evaluate(args[1]), ensure_ascii=False, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
