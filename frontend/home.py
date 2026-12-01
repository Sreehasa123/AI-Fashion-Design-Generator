"""Home page for STYLEGEN AI."""

from __future__ import annotations

import streamlit as st

from backend.ai.model_config import get_model_capabilities
from backend.services.design_service import DesignService
from backend.utils.fashion_catalog import GARMENTS_BY_COLLECTION
from config import AppConfig
from frontend.styles import (
    render_color_swatch_pill,
    render_hero,
    render_info_card,
    render_metric_card,
    render_section_header,
)


def render_home_page(config: AppConfig, service: DesignService) -> None:
    """Render the STYLEGEN AI landing dashboard."""
    render_hero(
        eyebrow="AI Couture & Apparel Studio",
        title="STYLEGEN AI",
        description=(
            "Design original garments, explore luxury fabric drapes, and synthesize studio-grade "
            "fashion imagery powered by real pretrained diffusion models."
        ),
    )

    counts = service.repository.count_by_status()
    total_garments = sum(len(v) for v in GARMENTS_BY_COLLECTION.values())
    capabilities = get_model_capabilities(config.active_model_id)

    if config.ai_provider == "local_diffusers":
        readiness_label = "Local Mode"
    elif config.ai_provider == "pollinations":
        readiness_label = "Key Set" if config.has_pollinations_api_key else "Ready (Free Tier)"
    else:
        readiness_label = "Ready" if config.active_provider_has_credentials else "Key Needed"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Saved Designs", str(counts.get("success", 0)))
    with col2:
        render_metric_card("Garment Silhouettes", str(total_garments))
    with col3:
        render_metric_card("AI Provider", config.ai_provider.upper())
    with col4:
        render_metric_card("API Status", readiness_label)

    if not config.active_provider_has_credentials:
        st.warning(
            f"**API Key Required for `{config.ai_provider}`:** "
            "Paste your API key into the left sidebar under **Studio Configuration** (or add it to `.env`), "
            "or switch **AI Provider** in the sidebar to `pollinations`, `together`, `fal`, or `local_diffusers`."
        )
        with st.expander("Provider Setup Guide", expanded=False):
            st.markdown(
                """
                - **Hugging Face (`huggingface`):** Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). If you hit **HTTP 402 Payment Required** (insufficient credits), switch providers in the sidebar.
                - **Pollinations AI (`pollinations`):** Supports free starter tiers / keys at [enter.pollinations.ai](https://enter.pollinations.ai).
                - **Together AI (`together`):** Create a key at [api.together.xyz/settings/api-keys](https://api.together.xyz/settings/api-keys) (supports `FLUX.1-schnell-Free`).
                - **Fal.ai (`fal`):** Create a key at [fal.ai/dashboard/keys](https://fal.ai/dashboard/keys).
                """
            )

    cta_col1, cta_col2 = st.columns([1.4, 2.6])
    with cta_col1:
        if st.button("Open Design Studio", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Create Fashion Design"
            st.rerun()
    with cta_col2:
        st.info(
            f"**Active Model:** `{capabilities.model_id}` ({capabilities.license_name}) — "
            f"{capabilities.description}"
        )

    render_section_header("Atelier Workflow")
    w1, w2, w3 = st.columns(3)
    with w1:
        render_info_card(
            "1. Dynamic Garment Specification",
            "Choose Collection, Garment Type, Fabric, Colour Palette, Occasion, Style, and "
            "garment-specific Sleeve, Neckline, Fit, and Saree drape controls.",
        )
    with w2:
        render_info_card(
            "2. Intelligent Prompt Synthesis",
            "Every validated attribute is compiled into a conflict-free couture photography "
            "prompt with textile descriptors and optional negative prompting.",
        )
    with w3:
        render_info_card(
            "3. Real Diffusion & Archive",
            "Generates PNG designs via Hugging Face Inference Providers or local Diffusers, "
            "extracts colour palettes via OpenCV, and archives metadata in SQLite.",
        )

    render_section_header("Recent Creations")
    recent = service.list_gallery_designs(limit=3)
    if not recent:
        st.info(
            "No AI-generated designs saved yet. Open **Create Fashion Design** to generate your "
            "first original outfit."
        )
    else:
        cols = st.columns(len(recent))
        for col, rec in zip(cols, recent):
            img_path = service.image_service.resolve_image_path(rec.image_path)
            with col:
                if img_path is not None:
                    st.image(str(img_path), use_container_width=True)
                st.markdown(f"**{rec.garment_type}** · {rec.collection}")
                st.caption(f"{rec.fabric} · {rec.occasion} · {rec.fashion_style}")
                swatches = render_color_swatch_pill(rec.primary_color, rec.primary_color_hex)
                if rec.secondary_color:
                    swatches += render_color_swatch_pill(rec.secondary_color, rec.secondary_color_hex)
                st.markdown(swatches, unsafe_allow_html=True)
