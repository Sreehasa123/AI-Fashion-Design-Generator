"""STYLEGEN AI - Main Streamlit Application Entrypoint."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from backend.services.design_service import DesignService
from config import configure_logging, load_config, save_hf_token_to_env
from frontend.about import render_about_page
from frontend.fashion_form import render_fashion_form_page
from frontend.gallery import render_gallery_page
from frontend.history import render_history_page
from frontend.home import render_home_page
from frontend.styles import inject_custom_css

PAGES = (
    "Home",
    "Create Fashion Design",
    "Design Gallery",
    "Design History",
    "About Project",
)


def main() -> None:
    """Configure page, initialize services, and route navigation."""
    st.set_page_config(
        page_title="STYLEGEN AI | Intelligent Fashion Design Generator",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    config = load_config()
    configure_logging(config.log_level)
    inject_custom_css()

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
        st.session_state["nav_page"] = "Home"
    if "pending_hf_token" in st.session_state:
        st.session_state["session_hf_token"] = st.session_state.pop("pending_hf_token")
    if "session_hf_token" not in st.session_state:
        st.session_state["session_hf_token"] = ""

    with st.sidebar:
        st.markdown(
            """
            <div class="sg-brand-box">
                <div class="sg-brand-title">STYLEGEN AI</div>
                <div class="sg-brand-sub">Intelligent Fashion Studio</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=list(PAGES),
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**Studio Configuration**")
        st.caption(f"Provider: `{config.ai_provider}`")
        st.caption(f"Model: `{config.active_model_id}`")

        if config.ai_provider == "huggingface":
            entered_token = st.text_input(
                "Hugging Face Token (HF_TOKEN)",
                type="password",
                placeholder="hf_...",
                help="Paste your Hugging Face Access Token here (masked; never logged or committed).",
                key="session_hf_token",
            ).strip()

            effective_token = entered_token or config.hf_token
            if effective_token:
                config = replace(config, hf_token=effective_token)
                st.success("HF_TOKEN configured")
                if entered_token and st.button(
                    "Save Token to Local .env",
                    key="save_hf_token_env_btn",
                    use_container_width=True,
                    help="Stores the token in your local git-ignored .env file so it persists across restarts.",
                ):
                    try:
                        save_hf_token_to_env(entered_token)
                        st.success("Saved to local .env (git-ignored).")
                    except Exception as exc:
                        st.error(f"Could not save .env: {exc}")
            else:
                st.warning("HF_TOKEN missing — paste token above or in .env")

    service = DesignService(config=config)

    if selected_page == "Home":
        render_home_page(config, service)
    elif selected_page == "Create Fashion Design":
        render_fashion_form_page(config, service)
    elif selected_page == "Design Gallery":
        render_gallery_page(config, service)
    elif selected_page == "Design History":
        render_history_page(config, service)
    elif selected_page == "About Project":
        render_about_page(config)


if __name__ == "__main__":
    main()
