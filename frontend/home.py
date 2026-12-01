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

    if config.ai_provider == "huggingface":
        readiness_label = "Ready" if config.has_hf_token else "Token Needed"
    else:
        readiness_label = "Local Mode"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Saved Designs", str(counts.get("success", 0)))
    with col2:
        render_metric_card("Garment Silhouettes", str(total_garments))
    with col3:
        render_metric_card("AI Provider", config.ai_provider.upper())
    with col4:
        render_metric_card("API Status", readiness_label)

    if config.ai_provider == "huggingface" and not config.has_hf_token:
        st.warning(
            "**Hugging Face API Token Required for Image Generation:** "
            "No `HF_TOKEN` was detected yet. Paste your Hugging Face Access Token into the "
            "**Hugging Face Token (HF_TOKEN)** box in the left sidebar (or save it in `.env`) "
            "to generate real AI fashion imagery."
        )
        with st.expander("Quick Setup Instructions (2 Minutes)", expanded=False):
            st.markdown(
                """
                1. Sign in to [Hugging Face](https://huggingface.co/settings/tokens) and create an Access Token with **Make calls to Inference Providers** enabled.
                2. Paste the token directly into the **Hugging Face Token (HF_TOKEN)** field in the left sidebar (and optionally click **Save Token to Local .env**).
                3. Or set `HF_TOKEN=hf_your_token_here` inside `.env` and refresh the page.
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
