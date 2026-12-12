"""filter_congestion, rank_departures 테스트.

손계산이 가능한 작은 샘플(실제 데이터 아님)을 원본 CSV와 같은 넓은 표 모양으로 만들어 쓴다.

샘플 (평일, 강남 2호선)
            07:00  07:30  08:00  08:30
  내선        40     60    100    (빈칸)
  외선        20     50     80     90
손계산 평균: 07:00=30, 07:30=55, 08:00=90, 08:30=90(외선만)
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import (  # noqa: E402
    ToolInputError,
    filter_congestion,
    load_congestion,
    rank_departures,
    tidy_congestion,
)

WIDE = pd.DataFrame(
    {
        "연번": [1, 2, 3, 4],
        "요일구분": ["평일", "평일", "토요일", "평일"],
        "호선": [2, 2, 2, 1],
        "역번호": [222, 222, 222, 132],  # 9000번대(지선) 행은 아래 test에서 따로 확인
        "출발역": ["강남", "강남", "강남", "시청"],
        "상하구분": ["내선", "외선", "내선", "상선"],
        "7시00분": [40, 20, 10, 30],
        "7시30분": [60, 50, 10, 30],
        "8시00분": [100, 80, 10, 30],
        "8시30분": [None, 90, 10, 30],
        "00시00분": [10, 5, 10, 30],
    }
)


@pytest.fixture
def df():
    return tidy_congestion(WIDE)


# ---------------------------------------------------------------- 불러오기
def test_load_cp949_csv_and_midnight(tmp_path):
    p = tmp_path / "subway_congestion.csv"
    WIDE.to_csv(p, index=False, encoding="cp949")  # 원본 CSV는 보통 cp949
    long = load_congestion(p)
    assert len(long) == 4 * 5  # 4행 × 시간대 5개
    assert "24:00" in set(long["시각"])  # 00시00분은 그날 자정으로 본다


def test_load_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/"):
        load_congestion(tmp_path / "없음.csv")


# ---------------------------------------------------------------- filter_congestion
def test_filter_basic_and_missing(df):
    out = filter_congestion(df, "강남역", line="2호선", day="평일", start="07:00", end="08:30")
    assert len(out) == 7  # 8칸 중 빈칸 1개 제거
    assert out.attrs["결측제거"] == 1
    assert set(out["요일"]) == {"평일"}
    assert out["분"].between(420, 510).all()


def test_filter_direction(df):
    out = filter_congestion(df, "강남", direction="외선", start="07:00", end="08:00")
    assert out["혼잡도"].tolist() == [20, 50, 80]


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"station": "없는역"}, "존재하지 않는 역"),
        ({"station": "강남", "start": "8시"}, "시각 형식 오류"),
        ({"station": "강남", "start": "25:00"}, "시각 형식 오류"),
        ({"station": "강남", "start": "09:00", "end": "07:00"}, "늦습니다"),
        ({"station": "강남", "line": 9}, "9호선 데이터가 없습니다"),
        ({"station": "강남", "direction": "상선"}, "방향은"),
        ({"station": "강남", "day": "월요일"}, "요일은"),
    ],
)
def test_filter_rejects_bad_input(df, kwargs, msg):
    with pytest.raises(ToolInputError, match=msg):
        filter_congestion(df, **kwargs)


# ---------------------------------------------------------------- rank_departures
def test_rank_hand_calculated(df):
    t = filter_congestion(df, "강남", line=2, day="평일", start="07:00", end="08:30")
    r = rank_departures(t, deadline="09:00", travel_min=35)
    # 08:30 출발은 09:05 도착이라 제외. 남은 후보를 평균 혼잡도 낮은 순으로.
    assert r["출발시각"].tolist() == ["07:00", "07:30", "08:00"]
    assert r["평균혼잡도"].tolist() == [30.0, 55.0, 90.0]
    assert r["도착예정"].tolist() == ["07:35", "08:05", "08:35"]
    assert r["순위"].tolist() == [1, 2, 3]


def test_rank_top_k_and_tie_prefers_later(df):
    t = filter_congestion(df, "시청", start="07:00", end="08:30")  # 모두 30으로 같음
    r = rank_departures(t, deadline="09:00", travel_min=20, top_k=2)
    assert r["출발시각"].tolist() == ["08:30", "08:00"]


@pytest.mark.parametrize(
    "deadline, travel, msg",
    [
        ("07:10", 35, "출발 가능 범위 밖"),
        ("9시", 35, "시각 형식 오류"),
        ("09:00", 0, "1~240"),
        ("09:00", "삼십", "정수"),
    ],
)
def test_rank_rejects_bad_input(df, deadline, travel, msg):
    t = filter_congestion(df, "강남", start="07:00", end="08:30")
    with pytest.raises(ToolInputError, match=msg):
        rank_departures(t, deadline=deadline, travel_min=travel)


def test_rank_empty_table():
    with pytest.raises(ToolInputError, match="비어"):
        rank_departures(pd.DataFrame(columns=["분", "혼잡도"]), "09:00", 30)


def test_zero_is_missing_and_branch_rows_dropped():
    extra = pd.DataFrame(
        {
            "연번": [5, 6],
            "요일구분": ["평일", "평일"],
            "호선": [2, 2],
            "역번호": [222, 9002],  # 9002 = 지선 측정값, 제외되어야 함
            "출발역": ["강남", "강남"],
            "상하구분": ["외선", "내선"],
            "7시00분": [0, 999],
            "7시30분": [0, 999],
            "8시00분": [0, 999],
            "8시30분": [0, 999],
            "00시00분": [0, 999],
        }
    )
    long = tidy_congestion(pd.concat([WIDE, extra]))
    assert long["혼잡도"].max() < 999  # 지선 행 없음
    out = filter_congestion(long, "강남", direction="외선", start="07:00", end="07:00")
    # 0은 결측 처리되어 원래 외선 값(20)만 남는다
    assert out["혼잡도"].tolist() == [20]
    assert out.attrs["결측제거"] == 1


def test_real_csv_if_present():
    """data/subway_congestion.csv 가 있으면 실제 데이터로 끝까지 돌려 본다."""
    path = Path(__file__).resolve().parent.parent / "data" / "subway_congestion.csv"
    if not path.exists():
        pytest.skip("실제 데이터 파일 없음")
    df = load_congestion(path)
    t = filter_congestion(df, "강남", line=2, direction="내선", start="07:00", end="09:00")
    r = rank_departures(t, deadline="09:00", travel_min=30)
    assert len(r) >= 1 and (r["평균혼잡도"] > 0).all()
