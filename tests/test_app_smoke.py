from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def test_app_renders_and_answers():
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.text_input(key="q").set_value("How much have I invested under 80C?").run()
    assert not at.exception
    assert any("1,44,000" in m.value for m in at.markdown)
    assert at.metric  # dashboard metrics rendered
