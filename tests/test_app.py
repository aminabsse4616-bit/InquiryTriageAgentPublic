"""Headless smoke test of the Streamlit app using streamlit.testing.AppTest."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_renders_without_exceptions():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Inquiry Triage Agent"


def test_sample_button_triage_flow():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button(key="sample_0").click().run()          # Study sample
    at.button[[b.label for b in at.button].index("🔎 Triage message")].click().run()
    assert not at.exception
    assert any("Auto-routed" in s.value or "Needs Human Review" in s.value for s in list(at.success) + list(at.warning))


def test_invalid_input_shows_error():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_area(key="message").input("🙏🙏🙏").run()
    at.button[[b.label for b in at.button].index("🔎 Triage message")].click().run()
    assert not at.exception
    assert any("Invalid input" in e.value for e in at.error)
