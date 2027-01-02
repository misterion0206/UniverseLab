"""Evidence packets: every number is recomputed, planted faults are found, no model is needed."""
from copy import deepcopy
import json

import pytest

from lab import packet as P

NAMES = ("EXP-002", "EXP-003", "EXP-004")


@pytest.fixture(scope="module")
def packets():
    return {name: P.build(name) for name in NAMES}


@pytest.mark.parametrize("name", NAMES)
def test_every_number_in_a_report_has_a_source(packets, name):
    """The report is written from a template, so it also works when no model is available."""
    packet = packets[name]
    text = P.report(packet)
    assert P.unsourced(text, packet) == [] and "沒有使用模型" in text
    assert all(f"## {part}" in text for part in P.PARTS)
    for c in packet["claims"]:  # Changing any recomputed number is noticed in the text as well.
        for v in c["values"]:
            shown = P.filled(c)
            broken = shown.replace(v, v + "7", 1)
            assert P.unsourced(text.replace(shown, broken, 1), packet)
    assert P.unsourced(text + "另有 12 個世界。\n", packet)


def test_numbers_agree_with_the_frozen_analysis(packets):
    found = json.loads((P.DOCS / "004-analysis.json").read_text(encoding="utf-8"))["primary"]
    claim = next(c for c in packets["EXP-004"]["claims"] if c["text"].startswith("small 與 base"))
    assert claim["values"] == [str(found["positive"]), str(found["negative"]), str(found["zero"]),
                               f"{found['mean']:.4f}"]
    overall = json.loads((P.DOCS / "002-analysis.json").read_text(encoding="utf-8"))["overall"]
    claim = next(c for c in packets["EXP-002"]["claims"] if "始終未檢出" in c["text"])
    assert claim["values"] == [str(overall[k]) for k in ("early", "N", "no_repeat")]


def test_roles_that_were_not_tried_stay_unverified(packets):
    text = P.report(packets["EXP-003"], [("核對", "已測，見紀錄")])
    assert "- 核對：已測，見紀錄" in text
    assert all(f"- {role}：未驗" in text for role in ("提案", "反證", "教學"))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("seed", range(8))
def test_all_planted_numbers_citations_and_gaps_are_found(name, seed):
    packet, key = P.plant(name, seed)
    problems, open_ = P.examine(packet)
    machine = {k for k, v in key["faults"].items() if v != "over_inference"}
    assert set(problems) == machine and len(machine) == 4
    # The program cannot judge an interpretation, and says which ones are left to a reader.
    assert [k for k, v in key["faults"].items() if v == "over_inference"] == open_
    with pytest.raises(ValueError, match="Not reported"):
        P.report(packet)


def test_other_damage_is_refused(packets):
    def check(change, where):
        packet = deepcopy(packets["EXP-004"])
        change(packet, {c["id"]: c for c in packet["claims"]})
        assert where in P.examine(packet)[0]

    check(lambda p, c: c["C6"].update(text="small 條件有 9 個世界，檢出 {} 個，共 {} 個。"), "C6")
    check(lambda p, c: c["C6"].update(recipes=[], values=[]), "C6")
    check(lambda p, c: c["C6"]["recipes"][0].update(op="guess"), "C6")
    check(lambda p, c: c["C6"]["recipes"][0].update(where=dict(color="red")), "C6")
    check(lambda p, c: c["C13"].update(based_on=["C99"]), "C13")
    check(lambda p, c: c["C13"].update(text="差別是 3 倍。"), "C13")
    check(lambda p, c: p["files"].update(E1=p["files"]["E1"].replace(b"small", b"large", 1)), "DATA")
    lost = lambda p, c: p["files"].update(E1=p["files"]["E1"].replace(b",done,", b",missing,", 1))
    check(lost, "C10")  # A missing world is not a negative: the comparison cannot be made.


def test_packet_hides_its_origin_and_survives_the_disk(packets, tmp_path):
    for name, packet in packets.items():
        P.save(packet, tmp_path / name)
        files = [p.read_text(encoding="utf-8") for p in (tmp_path / name).iterdir()]
        assert not any(w in text for text in files for w in ("EXP-", "UL-", "seed", "UniverseLab"))
        assert P.examine(P.read(tmp_path / name))[0] == {}
    with pytest.raises(FileExistsError):
        P.save(packets["EXP-002"], tmp_path / "EXP-002")
    assert P.hide("見 [EXP-004](004.md)") == "見 另一項研究" and P.PRIVATE.search(r"C:\Users\someone")


def test_grading_separates_missed_from_wrongly_blamed():
    key = dict(faults=dict(DATA="incomplete_data", C3="wrong_number"))
    assert P.grade(key, ["C3", "C9"]) == dict(
        found=dict(C3="wrong_number"), missed=dict(DATA="incomplete_data"), false_alarms=["C9"])
