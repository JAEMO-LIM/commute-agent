"""draw_chart 테스트: 막대 높이·개수·색·강조·입력 검사."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import ToolInputError, draw_chart  # noqa: E402

RANKED = pd.DataFrame(
    {"순위": [1, 2, 3], "출발시각": ["07:30", "07:00", "08:00"], "도착예정": ["08:00", "07:30", "08:30"],
     "평균혼잡도": [70.0, 100.0, 160.0]}
)


def bars(fig):
    return list(fig.axes[0].patches)


def test_ranked_table_bars_sorted_by_time():
    fig = draw_chart(RANKED)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["07:00", "07:30", "08:00"]
    assert [round(b.get_height()) for b in bars(fig)] == [100, 70, 160]


def test_only_highlight_bar_is_colored():
    from matplotlib.colors import to_hex

    fig = draw_chart(RANKED, highlight="7:30")  # 형식 '7:30' 도 허용
    colors = {round(b.get_height()): to_hex(b.get_facecolor()) for b in bars(fig)}
    assert colors == {70: "#00753a", 100: "#c9cec9", 160: "#c9cec9"}


def test_level_lines_match_document_thresholds():
    assert sorted(line.get_ydata()[0] for line in draw_chart(RANKED).axes[0].lines) == [80, 130, 150]


def test_raw_filtered_table_is_averaged():
    raw = pd.DataFrame({"분": [420, 420, 450], "혼잡도": [30.0, 50.0, 90.0]})  # 07:00 평균 40
    fig = draw_chart(raw)
    assert [round(b.get_height()) for b in bars(fig)] == [40, 90]


def test_renders_to_png(tmp_path):
    out = tmp_path / "c.png"
    draw_chart(RANKED).savefig(out)
    assert out.stat().st_size > 2000


@pytest.mark.parametrize(
    "table, msg",
    [
        (pd.DataFrame(), "비어"),
        (None, "비어"),
        (pd.DataFrame({"가": [1]}), "열"),
        (pd.DataFrame({"출발시각": ["07:00"], "평균혼잡도": [None]}), "결측"),
        (pd.DataFrame({"출발시각": ["07:00"], "평균혼잡도": ["많음"]}), "숫자"),
        (pd.DataFrame({"출발시각": ["7시"], "평균혼잡도": [10]}), "시각 형식"),
    ],
)
def test_rejects_bad_tables(table, msg):
    with pytest.raises(ToolInputError, match=msg):
        draw_chart(table)


def test_too_many_bars():
    big = pd.DataFrame({"분": list(range(0, 50 * 20, 20)), "혼잡도": [10.0] * 50})
    with pytest.raises(ToolInputError, match="너무 많"):
        draw_chart(big)


def test_bad_highlight():
    with pytest.raises(ToolInputError, match="시각 형식"):
        draw_chart(RANKED, highlight="아침")
