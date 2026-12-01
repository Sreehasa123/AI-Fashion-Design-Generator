"""Smoke tests verifying all Streamlit pages, token input UI, and dynamic form flows."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from config import save_hf_token_to_env

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_navigation_and_dynamic_form(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "smoke.db"))
    monkeypatch.setenv("OUTPUT_DIRECTORY", str(tmp_path / "generated_designs"))
    monkeypatch.delenv("HF_TOKEN", raising=False)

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
    preview_btn = [b for b in at.button if b.label == "Preview AI Prompt"][0]
    preview_btn.click().run()
    assert not at.exception
    assert at.session_state["previewed_prompt"]

    # Inline HF_TOKEN entry synchronizes cleanly with sidebar token state
    at.text_input(key="inline_hf_token_input").set_value("hf_test_ui_token").run()
    apply_btn = [b for b in at.button if b.label == "Apply Token"][0]
    apply_btn.click().run()
    assert not at.exception
    assert at.session_state["session_hf_token"] == "hf_test_ui_token"
    assert any("HF_TOKEN configured" in s.value for s in at.sidebar.success)

    # Switching providers in sidebar updates model choices cleanly
    for prov in ("pollinations", "together", "fal", "huggingface"):
        at.sidebar.selectbox(key="sidebar_ai_provider").set_value(prov).run()
        assert not at.exception


def test_save_hf_token_to_env(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("AI_PROVIDER=huggingface\nHF_TOKEN=\n", encoding="utf-8")
    save_hf_token_to_env("hf_saved_123", env_path=env_file)
    content = env_file.read_text(encoding="utf-8")
    assert "HF_TOKEN=hf_saved_123" in content
