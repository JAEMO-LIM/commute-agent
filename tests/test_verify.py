"""parse_level_rules, level_of, verify_plan 테스트 (손계산 값과 비교)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import ToolInputError, level_of, parse_level_rules, verify_plan  # noqa: E402

TABLE = "구분 여유 보통 주의 혼잡1 혼잡2\n혼잡도 80% 이하 80~130% 130%~150% 150~170% 170% 이상\n차내 상태 대부분 착석"
NAMES, TH = ["여유", "보통", "주의", "혼잡1", "혼잡2"], [80, 130, 150, 170]


def test_parse_real_looking_table():
    assert parse_level_rules("앞글 " + TABLE + " 뒷글") == (NAMES, TH)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "혼잡도는 150% 입니다",
        "구분 여유 보통 혼잡도 80% 이하 90~130% 130% 이상",  # 경계가 이어지지 않음
        "구분 여유 보통 혼잡도 80% 이하",  # 숫자 부족
        "구분 A B 혼잡도 80% 이하 80% 이상",  # 이름이 한글이 아님
    ],
)
def test_parse_rejects_what_it_cannot_read(text):
    assert parse_level_rules(text) is None


@pytest.mark.parametrize(
    "v, name",
    [(0, "여유"), (80, "여유"), (80.1, "보통"), (130, "보통"), (130.1, "주의"), (150, "주의"),
     (150.1, "혼잡1"), (170, "혼잡1"), (170.1, "혼잡2"), (999, "혼잡2")],
)
def test_level_of_boundaries(v, name):
    assert level_of(v, NAMES, TH) == name


RANKED = pd.DataFrame({"순위": [1, 2], "출발시각": ["07:00", "07:30"], "도착예정": ["07:30", "08:00"], "평균혼잡도": [28.5, 95.0]})


def test_verify_pass_and_levels():
    r = verify_plan(RANKED, "07:00", "09:00", 30, (NAMES, TH), "보통")
    assert r["passed"] and r["level"] == "여유" and r["avg"] == 28.5
    assert [c[1] for c in r["checks"]] == [True, True, True, True]
    r2 = verify_plan(RANKED, "7:30", "09:00", 30, (NAMES, TH))
    assert r2["passed"] and r2["level"] == "보통"


def test_verify_fails_on_level_limit():
    r = verify_plan(RANKED, "07:30", "09:00", 30, (NAMES, TH), "여유")
    assert not r["passed"] and r["checks"][-1][:2] == ("허용 단계", False)


def test_verify_deadline_violation():
    r = verify_plan(RANKED, "07:30", "07:50", 30, (NAMES, TH))  # 07:30+30=08:00 > 07:50
    assert not r["passed"] and ("도착 마감", False) == r["checks"][1][:2]


def test_verify_not_in_table():
    r = verify_plan(RANKED, "06:00", "09:00", 30, (NAMES, TH))
    assert not r["passed"] and r["avg"] is None and r["level"] is None


def test_verify_without_rules():
    r = verify_plan(RANKED, "07:00", "09:00", 30, None)
    assert r["passed"] and r["checks"][2][1] is None  # 모른다고 적고 통과
    r2 = verify_plan(RANKED, "07:00", "09:00", 30, None, "보통")
    assert not r2["passed"]  # 허용 단계가 있으면 규정을 모르는 채로 통과 불가


def test_verify_bad_max_level():
    with pytest.raises(ToolInputError, match="max_level"):
        verify_plan(RANKED, "07:00", "09:00", 30, (NAMES, TH), "엄청")
