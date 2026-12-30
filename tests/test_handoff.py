"""Catch unreadable handoffs before a new session has to rely on them."""
from pathlib import Path

import pytest

from tools.resume import current, links


def test_project_handoff():
    assert current()
    links()


@pytest.mark.parametrize("old,new", [
    ("| M1 |", "| M9999 |"),
    ("- 驗收：", "- 未知："),
    ("- 下一步：", "- 下一步：重複的工作\n- 下一步："),
])
def test_incomplete_handoff_is_detected(tmp_path, old, new):
    src = Path(__file__).resolve().parents[1] / "docs"
    dest = tmp_path / "docs"
    dest.mkdir()
    (dest / "PLAN.md").write_bytes((src / "PLAN.md").read_bytes())
    sample = (src / "PROGRESS.md").read_text(encoding="utf-8")
    assert old in sample
    (dest / "PROGRESS.md").write_text(sample.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError):
        current(tmp_path)
