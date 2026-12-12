import pathlib, re

def test_no_hardcoded_api_key():
    root = pathlib.Path(__file__).resolve().parent.parent
    for p in root.glob("*.py"):
        assert not re.search(r"AIza[0-9A-Za-z_\-]{20,}", p.read_text(encoding="utf-8")), p.name

def test_secrets_ignored():
    gi = (pathlib.Path(__file__).resolve().parent.parent / ".gitignore").read_text()
    assert ".streamlit/secrets.toml" in gi
