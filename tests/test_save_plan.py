"""tools.save_plan 테스트."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import MAX_SUMMARY_CHARS, ToolInputError, save_plan  # noqa: E402


def test_appends_lines_and_counts(tmp_path):
    p = tmp_path / "a" / "plans.jsonl"  # 폴더가 없어도 만든다
    r1 = save_plan("첫 추천", p)
    r2 = save_plan("  둘째 추천  ", p)
    assert (r1["count"], r2["count"]) == (1, 2) and r2["path"] == str(p)
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert [r["summary"] for r in rows] == ["첫 추천", "둘째 추천"]  # 덮어쓰지 않고 덧붙임, 앞뒤 공백 제거
    assert rows[0]["saved_at"].endswith("+09:00")


@pytest.mark.parametrize("bad", ["", "   ", None, 5, "가" * (MAX_SUMMARY_CHARS + 1)])
def test_rejects_bad_summary(tmp_path, bad):
    p = tmp_path / "p.jsonl"
    with pytest.raises(ToolInputError):
        save_plan(bad, p)
    assert not p.exists()


def test_max_length_is_ok(tmp_path):
    assert save_plan("가" * MAX_SUMMARY_CHARS, tmp_path / "p.jsonl")["count"] == 1
