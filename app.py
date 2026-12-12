"""Streamlit 화면 (SPEC.md 1절).

- 목표 입력 칸 + 예시 목표 버튼 3개
- 단계 기록: 생각 · 도구 · 관찰 · 「차단」 줄을 순서대로 표시
- 결과와 차트
- 승인 · 거절 단추: save_plan 을 실행하기 전에만 표시

실행: streamlit run app.py
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

import tools  # noqa: E402
from agent import MAX_STEPS, ApprovalRequest, Done, Step, iter_agent, llm_from_secrets  # noqa: E402
from harness import BLOCKED, ERROR, INVALID, OK, Harness  # noqa: E402

EXAMPLES = [
    "평일 아침 강남역 2호선 내선, 7시 이후에 출발해서 9시까지 도착해야 하고 30분 걸려. 너무 붐비지 않게 추천해 줘.",
    "평일 아침 신도림역 2호선 내선, 8시 30분까지 도착해야 하고 40분 걸려. 가장 한산한 시간으로 추천하고 결과를 저장해 줘.",
    "평일 저녁 시청역 2호선 외선 퇴근길, 20시까지 집에 도착해야 하고 35분 걸려. 6시 전후로 비교해 줘.",
]
STATUS_LABEL = {OK: "정상", ERROR: "오류(관찰로 전달됨)", BLOCKED: "차단", INVALID: "형식 오류(관찰로 전달됨)"}

EXAMPLE_LABELS = ["강남 출근길", "신도림 · 저장까지", "시청 퇴근길"]
TOOL_LABELS = {
    "search_docs": "안내 문서 검색",
    "filter_congestion": "혼잡도 데이터 조회",
    "rank_departures": "출발 시각 비교",
    "check_plan": "제약조건 검증",
    "draw_chart": "차트 작성",
    "save_plan": "추천 결과 저장",
    "finish": "최종 답 작성",
}
LINE_LIMIT = 90  # 단계 기록에 바로 보여 주는 관찰 글자 수
SCALE_MAX = 180  # 혼잡도 눈금의 오른쪽 끝(%)

st.set_page_config(page_title="덜 붐비는 출발 시각", page_icon=":material/directions_subway:",
                   layout="centered", initial_sidebar_state="collapsed")

CSS = """<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css');
html, body, .stApp, .stApp p, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3
  {font-family: 'Pretendard Variable', Pretendard, -apple-system, 'Apple SD Gothic Neo', sans-serif;}
.stApp {background: #F1F3F2;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 42rem; padding-top: 3.2rem; padding-bottom: 4rem;}
.hero h1 {font-size: 2rem !important; font-weight: 800; letter-spacing: -.035em; line-height: 1.3; padding: 0 !important; margin: 0;}
.hero p {color: #5B635E; margin: .5rem 0 .4rem; font-size: 1rem;}
.line {display: inline-block; background: #00A84D; color: #fff; border-radius: 99px; font-size: .75rem; font-weight: 700; padding: .15rem .65rem; margin-bottom: .7rem;}
[data-testid="stForm"], .st-key-log, .st-key-approval, .st-key-answer {background: #fff; border: 0; border-radius: 16px; box-shadow: 0 1px 3px rgba(20,30,25,.08); padding: 1.1rem 1.2rem;}
[data-testid="stTextInput"] div[data-baseweb="input"] {height: 3.2rem; border-radius: 10px;}
[data-testid="stFormSubmitButton"] button {width: 100%; height: 3rem; border-radius: 10px; font-weight: 700;}
[class*="st-key-ex"] button {border-radius: 99px; border: 0; background: #fff; box-shadow: 0 1px 3px rgba(20,30,25,.1); font-size: .85rem;}
.note {color: #7A827D; font-size: .78rem; text-align: center;}
h3 {font-size: 1.05rem !important; font-weight: 700; padding: 1.4rem 0 .2rem !important;}
.card {background: #fff; border-radius: 16px; box-shadow: 0 1px 3px rgba(20,30,25,.08); overflow: hidden;}
.top {padding: 1.4rem 1.4rem 1.2rem; background: #00753A; color: #fff;}
.top.fail {background: #3A3F3C;}
.top small {display: block; opacity: .8; font-size: .85rem;}
.top b {display: block; font-size: 3.6rem; font-weight: 800; letter-spacing: -.03em; line-height: 1.15; font-variant-numeric: tabular-nums;}
.top strong {display: block; font-size: 1.35rem; margin: .2rem 0 .4rem;}
.body {padding: 1.1rem 1.4rem 1.2rem;}
.big {font-size: 1.5rem; font-weight: 800;} .big em {font-style: normal; font-size: .95rem; font-weight: 600; margin-left: .45rem; color: #00753A;}
.label {color: #6B736E; font-size: .8rem;}
.gauge {position: relative; display: flex; gap: 2px; height: .6rem; margin: .7rem 0 .25rem;}
.gauge i {display: block; height: 100%;}
.gauge i:first-child {border-radius: 99px 0 0 99px;} .gauge i:nth-child(4) {border-radius: 0 99px 99px 0;}
.gauge u {position: absolute; top: -.28rem; width: .3rem; height: 1.15rem; margin-left: -.15rem; background: #17191C; border: 1px solid #fff; border-radius: 3px;}
.ticks {display: flex; font-size: .72rem; color: #7A827D;}
.facts {list-style: none; margin: 1rem 0 0 !important; padding: .9rem 0 0 !important; border-top: 1px solid #ECEFED;}
.facts li {margin: 0 0 .35rem !important; font-size: .92rem;}
.facts li::before {content: "✓"; color: #00753A; font-weight: 800; margin-right: .55rem;}
.facts li.no::before {content: "✕"; color: #B3261E;}
.source {margin-top: .8rem; font-size: .78rem; color: #6B736E; word-break: break-all;}
.st-key-log, .st-key-live {gap: 0;}
.step {position: relative; padding: .1rem 0 .85rem 1.6rem; border-left: 2px solid #DCE2DE; margin-left: .35rem;}
.step::before {content: ""; position: absolute; left: -.42rem; top: .4rem; width: .72rem; height: .72rem; border-radius: 50%; background: #00753A; border: 2px solid #fff;}
.step.blocked::before {background: #B3261E;} .step.error::before, .step.invalid::before {background: #C77700;}
.step .name {font-weight: 700; font-size: .92rem;}
.step .name span {font-weight: 400; color: #929A95; font-size: .75rem; margin-left: .4rem;}
.step .why, .step .saw {font-size: .8rem; color: #6B736E; line-height: 1.55; word-break: break-word;}
.step .saw {color: #3C433F;}
.step.blocked .saw {color: #B3261E; font-weight: 600;}
@media (max-width: 640px) {.top b {font-size: 3rem;} .hero h1 {font-size: 1.6rem !important;}}
</style>"""


@st.cache_resource(show_spinner="데이터와 문서를 불러오는 중…")
def load_resources():
    return tools.load_congestion(), tools.build_doc_index()


def get_harness() -> Harness:
    if "harness" not in st.session_state:
        df, index = load_resources()
        kwargs = {}
        if st.session_state.get("_plans_path"):  # 테스트용 저장 위치 바꾸기
            kwargs["plans_path"] = st.session_state["_plans_path"]
        st.session_state["harness"] = Harness(df, index, **kwargs)
    return st.session_state["harness"]


def get_llm():
    if st.session_state.get("_llm_override") is not None:  # 테스트용 가짜 LLM
        return st.session_state["_llm_override"]
    if "llm" not in st.session_state:
        try:
            st.session_state["llm"] = llm_from_secrets()
        except Exception as e:
            st.error(f"LLM 설정 오류: {e}")
            st.stop()
    return st.session_state["llm"]


# ---------------------------------------------------------------- 단계 기록 그리기
def plain(text: str) -> str:
    """LLM 이 쓴 글을 마크다운 기호에 깨지지 않게, 줄바꿈은 살려서 보여 준다 ('80~130%' 의 ~ 등)."""
    for ch in ("~", "$"):
        text = text.replace(ch, "\\" + ch)
    return text.replace("\n", "  \n")


def summarize(step: Step) -> str:
    """단계 기록에 바로 보여 줄 한 줄. 관찰 원문은 펼침 칸에 그대로 있다."""
    text = step.observation
    if step.action == "search_docs":
        found = dict.fromkeys(f"{name} {page}쪽" for name, page in re.findall(r"- \(([^,]+), (\d+)쪽", text))
        if found:
            return "찾은 근거: " + ", ".join(found)
    lines = text.splitlines()
    if step.action == "rank_departures" and len(lines) > 2:
        best = lines[2].split()
        return f"1위 {best[1]} 출발, {best[2]} 도착, 평균 혼잡도 {best[3]}%"
    if step.action == "check_plan" and lines:
        return next((ln for ln in lines if ln.startswith("결론:")), lines[-1])
    first = " ".join(text.split())
    return first if len(first) <= LINE_LIMIT else first[:LINE_LIMIT] + "…"


def step_html(step: Step) -> str:
    """단계 하나: 도구 · 생각 · 관찰 (차단 · 오류는 색으로 구분). LLM · 문서에서 온 글은 모두 이스케이프한다."""
    e = html.escape
    label = TOOL_LABELS.get(step.action, "허용되지 않은 요청" if step.status == BLOCKED else "응답 해석")
    state = "" if step.status == OK else f" · {STATUS_LABEL.get(step.status, step.status)}"
    why = f'<div class="why">생각: {e(" ".join(step.thought.split()))}</div>' if step.thought else ""
    if step.status == BLOCKED:
        saw = f"차단: {step.observation.removeprefix('차단:').strip()}"
    elif step.action == "finish" and step.status == OK:
        saw = ""
    else:
        saw = f"관찰: {summarize(step)}"
    saw = f'<div class="saw">{e(" ".join(saw.split()))}</div>' if saw else ""
    name = f'<div class="name">단계 {step.n} · {label}{state}<span>{e(step.action)}</span></div>'
    return f'<div class="step {step.status}">{name}{why}{saw}</div>'


def render_step(step: Step) -> None:
    st.markdown(step_html(step), unsafe_allow_html=True)


def gauge_html(value: float) -> str:
    edges = [0] + [limit for limit, _ in tools.LEVEL_LINES] + [SCALE_MAX]
    colors = ["#7FC29B", "#F2CF66", "#EE9B57", "#D9645A"]
    widths = [(b - a) / SCALE_MAX * 100 for a, b in zip(edges, edges[1:])]
    bars = "".join(f'<i style="width:{w:.2f}%;background:{c}"></i>' for w, c in zip(widths, colors))
    ticks = "".join(f'<span style="width:{w:.2f}%">{n}</span>' for w, n in zip(widths, ["여유", "보통", "주의", "혼잡"]))
    pos = min(max(value, 0), SCALE_MAX) / SCALE_MAX * 100
    return f'<div class="gauge">{bars}<u style="left:{pos:.2f}%"></u></div><div class="ticks">{ticks}</div>'


def board_html(check: dict, deadline: str, travel_min: int) -> str:
    """check_plan 이 계산한 값만으로 결과 카드를 만든다 (LLM 이 쓴 문장에서 숫자를 뽑지 않는다)."""
    e = html.escape
    arrive_min = tools.to_minutes(check["departure"]) + travel_min
    arrive, spare = tools.to_hhmm(arrive_min), tools.to_minutes(deadline) - arrive_min
    results = {name: ok for name, ok, _ in check["checks"]}
    facts = []
    if results.get("도착 마감"):
        margin = f"{spare}분 여유" if spare else "딱 맞춤"
        facts.append((True, f"{arrive} 도착, 마감 {tools.to_hhmm(tools.to_minutes(deadline))}까지 {margin}"))
    else:
        facts.append((False, f"{arrive} 도착이라 마감 {deadline}을 넘깁니다"))
    if check.get("max_level"):
        ok = results.get("허용 단계") is True
        facts.append((ok, f"허용하신 '{check['max_level']}' 단계 " + ("이내" if ok else "를 넘거나 확인할 수 없음")))
    if results.get("후보 확인") is False:
        facts.append((False, "비교한 후보에 없는 시각"))
    if check.get("level") is None:
        facts.append((False, "문서에서 혼잡 단계를 확인할 수 없음"))
    items = "".join(f'<li class="{"" if ok else "no"}">{e(t)}</li>' for ok, t in facts)

    if check["passed"]:
        top = f'<div class="top"><small>추천 출발 시각</small><b>{e(check["departure"])}</b><small>{e(arrive)} 도착 예정</small></div>'
    else:
        top = (f'<div class="top fail"><small>조건을 모두 만족하지 못합니다</small>'
               f'<strong>{e(check["departure"])} 출발로 확인한 결과</strong></div>')
    crowd = ""
    if check.get("avg") is not None:
        level = f"<em>{e(check['level'])}</em>" if check.get("level") else ""
        crowd = f'<div class="label">예상 혼잡도</div><div class="big">{check["avg"]}%{level}</div>{gauge_html(check["avg"])}'
    src = check.get("source")
    source = f'<div class="source">근거 문서: {e(src["문서"])}, {src["쪽"]}쪽</div>' if src else ""
    return f'<div class="card">{top}<div class="body">{crowd}<ul class="facts">{items}</ul>{source}</div></div>'


def render_result(run: dict) -> None:
    done: Done | None = run["done"]
    if done is None:
        return
    st.subheader("추천 결과")
    if done.stopped is None:
        if run.get("check"):
            st.markdown(board_html(run["check"], *run["rank_args"]), unsafe_allow_html=True)
        with st.container(key="answer"):
            st.markdown(plain(done.answer))
    else:
        st.warning(done.answer)
    charts = [s.artifacts["chart"] for s in run["steps"] if "chart" in s.artifacts]
    if charts:
        st.pyplot(charts[-1])
        st.caption("초록 막대가 후보 중 가장 덜 붐비는 출발 시각입니다.")


# ---------------------------------------------------------------- 실행 제어
def set_cmd(name: str, value: str | None = None) -> None:
    """버튼이 눌렸을 때 명령만 적어 둔다. 실제 실행은 다음 스크립트 실행에서 한다."""
    if name == "start":
        if value is None:  # '추천 받기' 단추: 지금 입력 칸에 적힌 글을 쓴다
            value = st.session_state.get("goal_text", "")
        st.session_state["goal_text"] = value
    st.session_state["_cmd"] = (name, value or "")


def advance(run: dict, live, reply: bool | None = None) -> None:
    """에이전트를 다음 승인 요청이나 종료까지 진행한다. 단계가 끝날 때마다 화면에 바로 보여 준다."""
    run["pending"] = None
    with st.spinner("에이전트가 일하는 중…"):
        while True:
            try:
                item = run["gen"].send(reply) if reply is not None else next(run["gen"])
            except StopIteration:
                break
            reply = None
            if isinstance(item, Step):
                run["steps"].append(item)
                with live:
                    render_step(item)
            elif isinstance(item, ApprovalRequest):
                run["pending"] = item
                break
            elif isinstance(item, Done):
                run["done"] = item
                if harness.last_check and harness.last_rank_args:  # 결과 판에 쓸 검증값을 남긴다
                    run["check"], run["rank_args"] = harness.last_check, harness.last_rank_args
                break
    st.rerun()


# ---------------------------------------------------------------- 화면
harness = get_harness()
st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.header("권한과 한도")
    st.caption(f"한 번에 최대 {MAX_STEPS}단계까지 처리하고, 넘으면 지금까지의 결과를 보여 줍니다.")
    for t in harness.tools.values():
        st.markdown(f"**{TOOL_LABELS[t.name]}** `{t.name}`  \n{'사용자 승인 후 실행' if t.permission == 'approval' else '자동 실행'}")
    st.caption("이 목록에 없는 도구는 실행하지 않고 「차단」으로 기록합니다.")

st.markdown('<div class="hero"><span class="line">서울 지하철</span><h1>몇 시에 나가면<br>덜 붐빌까요?</h1>'
            '<p>도착해야 하는 시각과 걸리는 시간을 알려 주세요.</p></div>', unsafe_allow_html=True)

with st.form("ask", border=False):
    st.text_input("목표", key="goal_text", label_visibility="collapsed",
                  placeholder="강남역 2호선 내선, 9시까지 도착, 30분 걸려")
    st.form_submit_button("추천 받기", type="primary", on_click=set_cmd, args=("start",), use_container_width=True)
cols = st.columns(len(EXAMPLES))
for i, (c, label, ex) in enumerate(zip(cols, EXAMPLE_LABELS, EXAMPLES)):
    c.button(label, help=ex, key=f"ex{i + 1}", on_click=set_cmd, args=("start", ex), use_container_width=True)
st.markdown('<div class="note">AI가 생성한 답이며 틀릴 수 있습니다. 실제 운행 정보를 함께 확인하세요.</div>', unsafe_allow_html=True)

cmd = st.session_state.pop("_cmd", None)
if cmd and cmd[0] == "start":
    st.session_state.pop("run", None)  # 새 목표를 시작하면 이전 기록은 지운다
run = st.session_state.get("run")
starting = bool(cmd) and cmd[0] == "start" and bool(cmd[1].strip())
answering = bool(cmd) and cmd[0] in ("approve", "reject") and bool(run) and bool(run["pending"])
reply = (cmd[0] == "approve") if answering else None

if cmd and cmd[0] == "start" and not starting:
    st.warning("목표를 입력해 주세요.")
if starting:
    llm = get_llm()
    run = {"goal": cmd[1].strip(), "steps": [], "pending": None, "done": None}
    run["gen"] = iter_agent(run["goal"], llm, harness)
    st.session_state["run"] = run

if run:
    if not (starting or answering):
        render_result(run)
        pending: ApprovalRequest | None = run["pending"]
        if pending:  # 승인 · 거절 단추는 save_plan 을 실행하기 전에만 보인다
            with st.container(key="approval"):
                st.markdown("**이 추천을 저장할까요?**  \n승인해야 파일에 저장합니다.")
                st.code(pending.args.get("summary", ""), language=None, wrap_lines=True)
                a, b = st.columns(2)
                a.button("승인", key="approve", type="primary", on_click=set_cmd, args=("approve",), use_container_width=True)
                b.button("거절", key="reject", on_click=set_cmd, args=("reject",), use_container_width=True)
    st.subheader("처리 과정")
    with st.container(key="log"):
        for s_ in run["steps"]:
            render_step(s_)
        if starting or answering:
            advance(run, st.container(key="live"), reply=reply)
    if run["steps"]:
        with st.expander("단계별 입력값과 관찰 원문"):
            for s_ in run["steps"]:
                st.markdown(f"**단계 {s_.n}** `{s_.action}`")
                if s_.args:
                    st.json(s_.args, expanded=False)
                st.text(s_.observation)
