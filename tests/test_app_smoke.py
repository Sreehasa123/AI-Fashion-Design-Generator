"""Smoke tests verifying all Streamlit pages and dynamic form flows render without errors."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_navigation_and_dynamic_form(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "smoke.db"))
    monkeypatch.setenv("OUTPUT_DIRECTORY", str(tmp_path / "generated_designs"))

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    for page in ("Create Fashion Design", "Design Gallery", "Design History", "About Project", "Home"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception

    # Switch to Create Fashion Design and verify garment-specific controls & prompt preview
    at.sidebar.radio[0].set_value("Create Fashion Design").run()
    at.selectbox(key="form_collection").set_value("Women").run()
    at.selectbox(key="form_garment").set_value("Saree").run()
    assert not at.exception
    assert any("Saree-Specific" in m.value for m in at.markdown)

    at.selectbox(key="form_garment").set_value("Skirt").run()
    assert not at.exception
    assert any("Sleeve design is not required" in i.value for i in at.info)

    # Preview AI Prompt button
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["previewed_prompt"]
