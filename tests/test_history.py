from pathlib import Path

import pytest

from tools.resume import LOG, ROOT, coverage, verify_append


def test_append_only_history():
    log = (ROOT / LOG).read_text(encoding="utf-8")
    prefix, first, rest = log.split("\n## ", 2)
    without_first = prefix + "\n## " + rest
    without_last = log.rsplit("\n## ", 1)[0]
    assert "M0" in first and "25 項通過" in log
    for damaged in (without_first, without_last, log.replace("25 項通過", "999 項通過")):
        with pytest.raises(ValueError):
            verify_append(log, damaged)
    with pytest.raises(ValueError):
        verify_append(log, log, changed=True)
    verify_append(without_last, log, changed=True)


def test_missing_requirement(tmp_path):
    source = Path("docs/COVERAGE.md")
    (tmp_path / "docs").mkdir()
    text = (ROOT / source).read_text(encoding="utf-8")
    (tmp_path / source).write_text(text.replace("| G27 |", "| G99 |"), encoding="utf-8")
    with pytest.raises(ValueError, match="G27"):
        coverage(tmp_path)
