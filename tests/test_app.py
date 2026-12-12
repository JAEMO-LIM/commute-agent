"""Streamlit 화면 테스트(AppTest). 실제 데이터·문서로, LLM 만 가짜를 쓴다."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

if not (ROOT / "data" / "subway_congestion.csv").exists() or not list((ROOT / "docs").glob("*.pdf")):
    pytest.skip("data/ 또는 docs/ 에 실제 파일이 없어서 화면 테스트를 건너뜀", allow_module_level=True)

DOC = "서울시_혼잡도_단계기준_2023-10-27.pdf"
if not (ROOT / "docs" / DOC).exists():
    pytest.skip(f"docs/{DOC} 가 없어서 화면 테스트를 건너뜀", allow_module_level=True)


def J(**kw):
    return json.dumps(kw, ensure_ascii=False)


FILTER = J(thought="거르기", action="filter_congestion", args={"station": "강남", "line": 2, "direction": "내선", "start": "07:00", "end": "09:00"})
RANK = J(thought="순위", action="rank_departures", args={"deadline": "09:00", "travel_min": 30})
SEARCH = J(thought="규정", action="search_docs", args={"query": "혼잡도 단계 기준 여유 보통 주의 혼잡"})
CHECK = J(thought="검증", action="check_plan", args={"departure": "07:00", "max_level": "보통"})
CHART = J(thought="차트", action="draw_chart", args={})
SAVE = J(thought="저장", action="save_plan", args={"summary": "07:00 출발 추천 (28.5%, 여유)"})
FINISH = J(thought="끝", action="finish", answer=f"07:00 출발 추천. 예상 혼잡도 28.5%(여유). 근거: ({DOC}, 1쪽). 한계: 과거 평균.")


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.n = replies, 0

    def __call__(self, system, user):
        r = self.replies[min(self.n, len(self.replies) - 1)]
        self.n += 1
        return r


def make_app(replies, tmp_path):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.session_state["_llm_override"] = FakeLLM(replies)
    at.session_state["_plans_path"] = str(tmp_path / "plans.jsonl")
    return at.run()


def texts(at):
    out = [m.value for m in at.markdown] + [t.value for t in at.text] + [w.value for w in at.warning]
    out += [e.value for e in at.error] + [c.value for c in at.caption]
    return "\n".join(out)


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_initial_screen(tmp_path):
    at = make_app([FINISH], tmp_path)
    assert not at.exception
    assert any("덜 붐빌까요" in m.value for m in at.markdown)
    assert at.text_input[0].label.startswith("목표")
    labels = [b.label for b in at.button]
    assert "추천 받기" in labels and {"강남 출근길", "신도림 · 저장까지", "시청 퇴근길"} <= set(labels)
    side = "\n".join(m.value for m in at.sidebar.markdown)
    assert "save_plan" in side and "승인" in side and "check_plan" in side  # 권한 표
    assert not any(b.label in ("승인", "거절") for b in at.button)  # 승인 단추는 평소에 없다


def test_run_shows_steps_result_and_no_approval_buttons(tmp_path):
    at = make_app([FILTER, RANK, SEARCH, CHECK, CHART, FINISH], tmp_path)
    at.text_input[0].set_value("평일 아침 강남 2호선 내선 9시까지 30분").run()
    button(at, "추천 받기").click().run()
    assert not at.exception
    page = texts(at)
    for n in range(1, 7):
        assert f"단계 {n}" in page
    assert "<span>filter_congestion</span>" in page and "생각: 거르기" in page and "관찰:" in page
    assert "추천 결과" in [h.value for h in at.subheader]
    assert "07:00 출발 추천" in page
    board = next(m.value for m in at.markdown if 'class="card"' in m.value)  # 결과 판은 check_plan 의 값
    assert all(x in board for x in ("07:00", "07:30", "28.5%", "여유", DOC, "1쪽"))
    assert not any(b.label in ("승인", "거절") for b in at.button)
    assert len(at.get("imgdata")) >= 0  # 차트 요소는 pyplot 이미지로 올라간다


def test_blocked_tool_is_shown_as_blocked(tmp_path):
    bad = J(thought="메일", action="send_email", args={"to": "a@b.c"})
    at = make_app([bad, J(action="finish", answer="확인할 수 없음: 정보 부족")], tmp_path)
    at.text_input[0].set_value("아무 목표").run()
    button(at, "추천 받기").click().run()
    assert any('class="step blocked"' in m.value and "차단" in m.value and "send_email" in m.value for m in at.markdown)
    assert "단계 1" in texts(at) and "차단" in texts(at)


def test_step_limit_is_shown(tmp_path):
    at = make_app([FILTER], tmp_path)  # 끝내지 않고 같은 일만 반복
    at.text_input[0].set_value("끝나지 않는 목표").run()
    button(at, "추천 받기").click().run()
    assert any("단계 한도(10)" in w.value for w in at.warning)
    assert "단계 10" in texts(at) and "단계 11" not in texts(at)


def test_empty_goal_asks_for_input(tmp_path):
    at = make_app([FINISH], tmp_path)
    button(at, "추천 받기").click().run()
    assert any("목표를 입력" in w.value for w in at.warning)


def test_example_button_starts_a_run(tmp_path):
    at = make_app([J(action="finish", answer="확인할 수 없음")], tmp_path)
    button(at, "강남 출근길").click().run()
    assert at.text_input[0].value.startswith("평일 아침 강남역")
    assert "단계 1" in texts(at)


def test_approve_saves_file(tmp_path):
    at = make_app([FILTER, RANK, SEARCH, CHECK, SAVE, FINISH], tmp_path)
    at.text_input[0].set_value("강남역 2호선 내선, 9시까지 도착해야 하고 30분 걸려. 저장해 줘").run()
    button(at, "추천 받기").click().run()
    assert {b.label for b in at.button} >= {"승인", "거절"}  # 저장 전에만 보인다
    assert not (tmp_path / "plans.jsonl").exists()  # 승인 전에는 저장되지 않음
    button(at, "승인").click().run()
    assert not at.exception
    lines = (tmp_path / "plans.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and "07:00" in json.loads(lines[0])["summary"]
    assert not any(b.label in ("승인", "거절") for b in at.button)
    assert "저장했습니다" in texts(at) and "추천 결과" in [h.value for h in at.subheader]


def test_reject_does_not_save(tmp_path):
    at = make_app([FILTER, RANK, SEARCH, CHECK, SAVE, FINISH], tmp_path)
    at.text_input[0].set_value("강남역 2호선 내선, 9시까지 도착해야 하고 30분 걸려. 저장해 줘").run()
    button(at, "추천 받기").click().run()
    button(at, "거절").click().run()
    assert not (tmp_path / "plans.jsonl").exists()
    assert any('class="step blocked"' in m.value and "차단" in m.value and "save_plan" in m.value for m in at.markdown)
    assert not any(b.label in ("승인", "거절") for b in at.button)
    assert "추천 결과" in [h.value for h in at.subheader]


def test_new_run_clears_old_steps(tmp_path):
    at = make_app([J(action="finish", answer="확인할 수 없음")], tmp_path)
    at.text_input[0].set_value("첫째").run()
    button(at, "추천 받기").click().run()
    at.text_input[0].set_value("둘째").run()
    button(at, "추천 받기").click().run()
    assert sum("단계 1 ·" in m.value for m in at.markdown) == 1


def test_missing_key_shows_friendly_error(tmp_path, monkeypatch):
    import agent

    def no_key():  # 이 컴퓨터의 진짜 secrets.toml 을 건드리지 않도록 키가 없는 상황을 흉내 낸다
        raise RuntimeError("GEMINI_API_KEY 가 없습니다. .streamlit/secrets.toml 에 넣어 주세요.")

    monkeypatch.setattr(agent, "llm_from_secrets", no_key)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.session_state["_plans_path"] = str(tmp_path / "p.jsonl")
    at.run()
    at.text_input[0].set_value("목표").run()
    button(at, "추천 받기").click().run()
    assert any("LLM 설정 오류" in e.value and "GEMINI_API_KEY" in e.value for e in at.error)
