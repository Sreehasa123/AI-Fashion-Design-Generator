"""STYLEGEN AI - Main Streamlit Application Entrypoint."""

from __future__ import annotations

import streamlit as st

from backend.services.design_service import DesignService
from config import configure_logging, load_config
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

    service = DesignService(config=config)

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
        st.session_state["nav_page"] = "Home"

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
            if config.has_hf_token:
                st.success("HF_TOKEN configured")
            else:
                st.warning("HF_TOKEN missing (.env)")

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
