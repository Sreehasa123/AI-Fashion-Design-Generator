"""STYLEGEN AI - Main Streamlit Application Entrypoint."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from backend.ai.model_config import PROVIDER_LABELS, SUPPORTED_PROVIDERS
from backend.services.design_service import DesignService
from config import configure_logging, load_config, save_env_setting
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

PROVIDER_CREDENTIAL_FIELDS = {
    "huggingface": {
        "env_key": "HF_TOKEN",
        "label": "Hugging Face Token (HF_TOKEN)",
        "placeholder": "hf_...",
        "session_key": "session_hf_token",
        "pending_key": "pending_hf_token",
        "config_attr": "hf_token",
        "required": True,
    },
    "pollinations": {
        "env_key": "POLLINATIONS_API_KEY",
        "label": "Pollinations API Key (optional)",
        "placeholder": "sk_... (from enter.pollinations.ai)",
        "session_key": "session_pollinations_key",
        "pending_key": "pending_pollinations_key",
        "config_attr": "pollinations_api_key",
        "required": False,
    },
    "together": {
        "env_key": "TOGETHER_API_KEY",
        "label": "Together AI API Key",
        "placeholder": "together_...",
        "session_key": "session_together_key",
        "pending_key": "pending_together_key",
        "config_attr": "together_api_key",
        "required": True,
    },
    "fal": {
        "env_key": "FAL_KEY",
        "label": "Fal.ai API Key (FAL_KEY)",
        "placeholder": "key_...",
        "session_key": "session_fal_key",
        "pending_key": "pending_fal_key",
        "config_attr": "fal_key",
        "required": True,
    },
}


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

    for spec in PROVIDER_CREDENTIAL_FIELDS.values():
        if spec["pending_key"] in st.session_state:
            st.session_state[spec["session_key"]] = st.session_state.pop(spec["pending_key"])
        if spec["session_key"] not in st.session_state:
            st.session_state[spec["session_key"]] = ""

    default_provider = (
        config.ai_provider if config.ai_provider in SUPPORTED_PROVIDERS else "huggingface"
    )
    if "sidebar_ai_provider" not in st.session_state:
        st.session_state["sidebar_ai_provider"] = default_provider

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

        selected_provider = st.selectbox(
            "AI Provider",
            options=list(SUPPORTED_PROVIDERS),
            format_func=lambda p: PROVIDER_LABELS.get(p, p),
            key="sidebar_ai_provider",
            help="Switch image generation providers at runtime or via AI_PROVIDER in .env.",
        )
        config = replace(config, ai_provider=selected_provider)
        st.caption(f"Model: `{config.active_model_id}`")

        cred_spec = PROVIDER_CREDENTIAL_FIELDS.get(selected_provider)
        if cred_spec is not None:
            entered_secret = st.text_input(
                cred_spec["label"],
                type="password",
                placeholder=cred_spec["placeholder"],
                help="Stored only in your active browser session unless saved to local .env.",
                key=cred_spec["session_key"],
            ).strip()

            env_secret = getattr(config, cred_spec["config_attr"])
            effective_secret = entered_secret or env_secret
            if effective_secret:
                config = replace(config, **{cred_spec["config_attr"]: effective_secret})
                st.success(f"{cred_spec['env_key']} configured")
                if entered_secret and st.button(
                    "Save Provider & Key to .env",
                    key=f"save_env_{selected_provider}",
                    use_container_width=True,
                    help="Saves AI_PROVIDER and this key into your local git-ignored .env file.",
                ):
                    try:
                        save_env_setting("AI_PROVIDER", selected_provider)
                        save_env_setting(cred_spec["env_key"], entered_secret)
                        st.success("Saved to local .env (git-ignored).")
                    except Exception as exc:
                        st.error(f"Could not save .env: {exc}")
            else:
                if cred_spec["required"]:
                    st.warning(f"{cred_spec['env_key']} missing — paste above or in .env")
                else:
                    st.info(
                        "Optional API key (leave blank for anonymous tier or paste key from enter.pollinations.ai)."
                    )
        else:
            st.info("Local Diffusers mode requires `torch` + `diffusers` and a local GPU.")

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
