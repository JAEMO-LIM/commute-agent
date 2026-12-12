"""grounding_problems: 도구 인자가 사용자의 목표 문장에 근거가 있는지."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import grounding_problems as gp  # noqa: E402


@pytest.mark.parametrize(
    "goal, deadline, travel",
    [
        ("9시까지 도착해야 하고 30분 걸려요", "09:00", 30),
        ("8시 45분까지 도착, 35분 걸려요", "08:45", 35),
        ("08:30까지 도착해야 하고 40분 걸려", "08:30", 40),
        ("8시 반까지 가야 하고 1시간 걸려", "08:30", 60),
        ("아홉 시까지 도착, 한 시간 반 걸려요", "09:00", 90),
        ("1시간 20분 걸려요. 저녁 8시까지 도착", "20:00", 80),  # 오후는 12시간 뒤도 같은 시각
        ("20시까지 집에 도착해야 하고 35분 걸려", "20:00", 35),
    ],
)
def test_values_in_goal_are_accepted(goal, deadline, travel):
    assert gp(goal, deadline=deadline, travel_min=travel) == []


@pytest.mark.parametrize(
    "goal, deadline, travel, expect",
    [
        ("가장 한산한 출발 시각을 알려 줘", "09:00", 30, ["도착 마감", "소요 시간"]),
        ("9시까지 도착해야 해요", "09:00", 30, ["소요 시간"]),
        ("30분 걸려요", "09:00", 30, ["도착 마감"]),
        ("9시까지 도착해야 하고 30분 걸려요", "10:00", 30, ["도착 마감"]),
        ("8시 30분까지 도착해야 해요", "08:30", 30, ["소요 시간"]),  # 시각의 '30분'은 소요 시간이 아니다
    ],
)
def test_invented_values_are_found(goal, deadline, travel, expect):
    problems = " ".join(gp(goal, deadline=deadline, travel_min=travel))
    assert all(e in problems for e in expect)
    assert len(gp(goal, deadline=deadline, travel_min=travel)) == len(expect)


@pytest.mark.parametrize(
    "goal, line, direction, n_problems",
    [
        ("강남역 2호선 내선이에요", 2, "내선", 0),
        ("강남역 2호선 내선이에요", "2호선", "내선", 0),
        ("강남역에서 시청역까지 가요", 2, "외선", 2),
        ("강남역 2호선이에요", 2, "내선", 1),
        ("12호선 가요", 2, None, 1),  # '12호선' 안의 '2호선'은 2호선이 아니다
        ("5호선 상행으로 가요", 5, "상선", 0),
        ("5호선 하행으로 가요", 5, "상선", 1),
    ],
)
def test_line_and_direction(goal, line, direction, n_problems):
    assert len(gp(goal, line=line, direction=direction)) == n_problems
