"""Python 3.9 호환 검사.

개발 환경이 3.9 일 수 있다. 'str | None' 같은 새 문법의 타입 표기는 파일 맨 위에
`from __future__ import annotations` 가 있어야 3.9 에서 동작한다. 그것을 코드로 확인한다.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _annotations(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for a in [*node.args.args, *node.args.kwonlyargs, node.args.vararg, node.args.kwarg]:
                if a is not None and a.annotation is not None:
                    yield a.annotation
            if node.returns is not None:
                yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation


def test_pipe_annotations_have_future_import():
    bad = []
    for path in [*ROOT.glob("*.py"), *(ROOT / "tests").glob("*.py")]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        has_future = any(
            isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names)
            for n in tree.body
        )
        uses_pipe = any(
            isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)
            for ann in _annotations(tree)
            for sub in ast.walk(ann)
        )
        if uses_pipe and not has_future:
            bad.append(path.name)
    assert not bad, f"'X | Y' 타입 표기가 있는데 `from __future__ import annotations` 가 없는 파일: {bad}"


def test_no_match_statement():
    """match 문(3.10+)은 쓰지 않는다. (3.9 에서는 파싱 자체가 실패하므로 새 파이썬에서만 의미가 있다)"""
    match_node = getattr(ast, "Match", None)
    if match_node is None:
        return
    for path in ROOT.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert not any(isinstance(n, match_node) for n in ast.walk(tree)), path.name
