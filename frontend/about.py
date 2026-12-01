"""About Project page documenting architecture, AI model selection, and setup."""

from __future__ import annotations

import streamlit as st

from backend.ai.model_config import MODEL_REGISTRY
from config import AppConfig
from frontend.styles import render_hero, render_info_card, render_section_header


def render_about_page(config: AppConfig) -> None:
    """Render architecture, model rationale, and configuration guide."""
    render_hero(
        eyebrow="Engineering & Architecture",
        title="About STYLEGEN AI",
        description=(
            "A full-stack AI fashion design studio combining structured domain validation, "
            "intelligent prompt engineering, real diffusion inference, OpenCV colour analysis, "
            "and SQLite persistence."
        ),
    )

    render_section_header("System Architecture")
    a1, a2 = st.columns(2)
    with a1:
        render_info_card(
            "Modular Separation of Concerns",
            "Frontend Streamlit pages (`frontend/`) communicate strictly with backend services "
            "(`backend/services/`) rather than calling AI APIs or SQLite directly. Validation, "
            "prompt synthesis, AI provider routing, and image persistence are cleanly decoupled.",
        )
    with a2:
        render_info_card(
            "Pluggable AI Provider Layer",
            "Supports multiple interchangeable text-to-image backends: Hugging Face Inference "
            "Providers (`huggingface`), Pollinations AI (`pollinations`), Together AI (`together`), "
            "Fal.ai (`fal`), and local PyTorch Diffusers (`local_diffusers`), configured via "
            "environment variables or the sidebar switcher with zero hardcoded secrets.",
        )

    render_section_header("Selected AI Models & Justification")
    for model_id, caps in MODEL_REGISTRY.items():
        with st.expander(f"{caps.display_name} (`{model_id}`)", expanded=(model_id == config.active_model_id)):
            st.write(caps.description)
            st.markdown(
                f"- **License:** {caps.license_name}\n"
                f"- **Hardware:** {caps.hardware_requirement}\n"
                f"- **Cost & Availability:** {caps.cost_note}\n"
                f"- **Negative Prompt Support:** {'Yes' if caps.supports_negative_prompt else 'No (distilled flow architecture)'}\n"
                f"- **Guidance Scale Support:** {'Yes' if caps.supports_guidance_scale else 'No (distilled 1-4 step schedule)'}\n"
                f"- **Default Steps:** {caps.default_steps} (range {caps.min_steps}-{caps.max_steps})"
            )

    render_section_header("Responsible Design & Limitations")
    st.markdown(
        """
        - **Visual Concept Output Only:** Generated images are creative apparel concepts for ideation and presentation; they are not graded sewing patterns or factory tech packs.
        - **Adult & Tasteful Presentation:** Human model presentations strictly depict adult fashion models and exclude explicit or sexualized prompts.
        - **No Fake Fallbacks:** If API credentials are missing or inference fails, STYLEGEN AI displays clear diagnostic guidance instead of substituting placeholder imagery.
        """
    )

    render_section_header("Active Runtime Summary (Sanitized)")
    st.json(config.public_summary())
