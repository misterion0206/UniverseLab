import copy
from pathlib import Path
import socket
import tomllib

import pytest

from tools import literature as L

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def index():
    return copy.deepcopy(L.load())


def claim(index, name):
    return next(c for c in index["claim"] if c["id"] == name)


def test_the_whole_index_is_checked_without_a_network(monkeypatch, capsys):
    def no_network(*_, **__):
        raise OSError("offline")
    for name in ("socket", "create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, no_network)
    assert L.main([]) == 0
    assert L.main(["C-004"]) == 0
    shown = capsys.readouterr().out
    assert "C-004a（已更正" in shown and "更正原因" in shown and "docs/experiments/004-results.csv" in shown


def test_every_finished_experiment_is_compared_with_the_literature(index):
    done = tomllib.loads((ROOT / "docs/experiments/evidence.toml").read_text(encoding="utf-8"))
    current = {c["about"]: c for c in index["claim"] if c["state"] == "current"}
    for study in done:
        assert current[study]["near"] and current[study]["searches"], study


def test_old_versions_stay_findable_but_cannot_be_evidence(index):
    assert [c["id"] for c in L.history(index, "C-004")] == ["C-004", "C-004a"]
    assert L.cite(index, "C-004")["state"] == "current"
    for name, why in (("C-004a", "see C-004"), ("C-044a", "withdrawn"), ("C-999", "not listed")):
        with pytest.raises(ValueError, match=why):
            L.cite(index, name)


def test_nothing_may_rest_on_a_withdrawn_claim(index):
    L.check(index)
    claim(index, "C-006")["rests_on"] = ["C-044a"]
    with pytest.raises(ValueError, match="rests on C-044a"):
        L.check(index)
    with pytest.raises(ValueError, match="withdrawn"):
        L.cite(index, "C-006")


def test_memory_may_not_keep_a_withdrawn_claim_as_current(index):
    text = claim(index, "C-004a")["text"]
    L.check(index, notes=[dict(id="N1", state="superseded", text=text)])
    with pytest.raises(ValueError, match="N1"):
        L.check(index, notes=[dict(id="N1", state="current", text=f"所以{text}。")])


def test_local_novelty_says_nothing_about_the_literature(index):
    c = claim(index, "C-045")
    assert (c["local"], c["standing"]) == ("unseen", "unsearched")
    for standing in ("known", "variant", "not_found", "original"):
        c["standing"] = standing
        with pytest.raises(ValueError, match="search"):
            L.check(index)


def test_originality_needs_sources_that_were_read(index):
    c = claim(index, "C-006")
    c["standing"] = "original"
    assert len(c["searches"]) >= 3
    with pytest.raises(ValueError, match="read in full"):
        L.check(index)
    for s in index["source"]:
        s.update(read="full", via="")
    L.check(index)
    c["near"] = []
    with pytest.raises(ValueError, match="originality"):
        L.check(index)


def test_pages_may_not_claim_what_no_claim_earned(index):
    L.check(index, pages={"docs/x.md": "這不是新現象，也不代表原創。"})
    with pytest.raises(ValueError, match="首次發現"):
        L.check(index, pages={"docs/x.md": "這是首次發現的行為。"})


@pytest.mark.parametrize("name,change,why", [
    ("C-006", dict(text="檢出 rewired 2000／2048"), "verbatim"),
    ("C-006", dict(evidence=[]), "no evidence"),
    ("C-006", dict(evidence=["docs/experiments/none.csv"]), "not a public file"),
    ("C-006", dict(near=[]), "no paper"),
    ("C-006", dict(state="withdrawn"), "states its reason"),
    ("C-004", dict(replaces="", reason="", reason_source=""), "exactly one newer"),
    ("C-004a", dict(state="current"), "exactly one newer"),
    ("C-006", dict(local="new"), "local history"),
])
def test_broken_entries_are_refused(index, name, change, why):
    claim(index, name).update(change)
    with pytest.raises(ValueError, match=why):
        L.check(index)


def test_an_unread_paper_names_who_cites_it(index):
    next(s for s in index["source"] if s["id"] == "S-HUANG-2003")["via"] = ""
    with pytest.raises(ValueError, match="cites it"):
        L.check(index)
