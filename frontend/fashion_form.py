"""Dynamic fashion design customization studio and AI generation page."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import streamlit as st

from backend.ai.model_config import (
    MODEL_REGISTRY,
    PROVIDER_LABELS,
    ModelConfigurationError,
    get_models_for_provider,
)
from backend.ai.providers.base_provider import AIProviderError, PaymentRequiredError
from backend.database.models import DesignRecord
from backend.services.design_service import DesignService
from backend.utils.fashion_catalog import (
    COLLECTIONS,
    FABRICS,
    FASHION_STYLES,
    OCCASIONS,
    PATTERNS,
    PRESENTATION_MODES,
    PRESET_COLORS,
    SAREE_BORDER_DETAILS,
    SAREE_DRAPE_STYLES,
    get_compatible_options,
    get_garments_for_collection,
)
from backend.utils.validators import MAX_CUSTOM_PROMPT_LENGTH, ValidationError
from config import AppConfig
from frontend.styles import (
    render_color_swatch_pill,
    render_hero,
    render_section_header,
)


def _render_color_controls(prefix: str, required: bool = True) -> tuple[str, str]:
    """Render synchronized preset selector, custom colour name, and colour picker."""
    preset_options = list(PRESET_COLORS.keys()) if required else ["None"] + list(PRESET_COLORS.keys())
    default_index = preset_options.index("Lavender") if required and "Lavender" in preset_options else 0

    selected_preset = st.selectbox(
        f"{prefix} Colour Preset",
        options=preset_options,
        index=default_index,
        key=f"{prefix.lower()}_preset",
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        custom_label = st.text_input(
            f"Custom {prefix} Colour (optional)",
            value="",
            max_chars=40,
            placeholder="e.g., Dusty Rose, Royal Peacock Blue",
            key=f"{prefix.lower()}_custom",
        )
    with c2:
        default_hex = PRESET_COLORS.get(selected_preset, "#D4AF37" if not required else "#B57EDC")
        picked_hex = st.color_picker(
            "Picker",
            value=default_hex,
            key=f"{prefix.lower()}_picker",
        )

    if custom_label.strip():
        return custom_label.strip(), picked_hex
    if selected_preset == "None":
        return "", ""
    return selected_preset, picked_hex


def _render_generated_results(
    records: List[DesignRecord],
    service: DesignService,
) -> None:
    """Display generated PNG design(s), colour extraction, metadata, and download buttons."""
    render_section_header("Generated Fashion Design")

    if len(records) == 1:
        rec = records[0]
        img_col, meta_col = st.columns([1.35, 1.0])
        img_path = service.image_service.resolve_image_path(rec.image_path)
        with img_col:
            if img_path is not None:
                st.image(str(img_path), caption=f"{rec.garment_type} ({rec.width}x{rec.height}px)", use_container_width=True)
        with meta_col:
            st.markdown(f"### {rec.garment_type} · {rec.collection}")
            st.markdown(
                render_color_swatch_pill(rec.primary_color, rec.primary_color_hex)
                + (
                    render_color_swatch_pill(rec.secondary_color, rec.secondary_color_hex)
                    if rec.secondary_color
                    else ""
                ),
                unsafe_allow_html=True,
            )
            st.write(f"**Fabric:** {rec.fabric} | **Pattern:** {rec.pattern}")
            st.write(f"**Occasion:** {rec.occasion} | **Style:** {rec.fashion_style}")
            st.write(f"**Fit / Silhouette:** {rec.fit_silhouette}")
            if rec.sleeve_design:
                st.write(f"**Sleeves:** {rec.sleeve_design}")
            if rec.neck_design:
                st.write(f"**Neckline:** {rec.neck_design}")
            st.write(f"**Model:** `{rec.model_id}` via `{rec.ai_provider}`")
            st.write(f"**Seed:** `{rec.seed_used}` | **Render Time:** `{rec.elapsed_seconds}s`")

            if rec.dominant_colors:
                st.markdown("**Extracted Palette (OpenCV):**")
                palette_html = "".join(render_color_swatch_pill(c, c) for c in rec.dominant_colors)
                st.markdown(palette_html, unsafe_allow_html=True)

            img_bytes = service.image_service.load_image_bytes(rec.image_path)
            if img_bytes:
                st.download_button(
                    label="Download PNG Design",
                    data=img_bytes,
                    file_name=f"stylegen_{rec.garment_type.lower().replace(' ', '_')}_{rec.design_id[:8]}.png",
                    mime="image/png",
                    type="primary",
                    use_container_width=True,
                    key=f"dl_latest_{rec.design_id}",
                )
    else:
        cols = st.columns(2)
        for idx, rec in enumerate(records):
            with cols[idx % 2]:
                img_path = service.image_service.resolve_image_path(rec.image_path)
                if img_path is not None:
                    st.image(str(img_path), caption=f"Variation {idx + 1} · Seed {rec.seed_used}", use_container_width=True)
                st.caption(f"{rec.garment_type} | {rec.fabric} | {rec.elapsed_seconds}s")
                img_bytes = service.image_service.load_image_bytes(rec.image_path)
                if img_bytes:
                    st.download_button(
                        label=f"Download Variation {idx + 1} (PNG)",
                        data=img_bytes,
                        file_name=f"stylegen_{rec.garment_type.lower().replace(' ', '_')}_v{idx+1}_{rec.design_id[:8]}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_var_{rec.design_id}",
                    )

    st.caption(
        "Note: Generated designs are AI-rendered visual fashion concepts for creative ideation "
        "and are not technical sewing patterns or graded manufacturing specs."
    )


def render_fashion_form_page(config: AppConfig, service: DesignService) -> None:
    """Render the interactive fashion customization studio."""
    render_hero(
        eyebrow="Interactive Design Atelier",
        title="Create Fashion Design",
        description=(
            "Configure garment architecture, textile, colour palette, and presentation styling. "
            "Options dynamically adapt to your selected garment to prevent incompatible combinations."
        ),
    )

    if not config.active_provider_has_credentials:
        provider_label = PROVIDER_LABELS.get(config.ai_provider, config.ai_provider)
        pending_map = {
            "huggingface": ("HF_TOKEN", "pending_hf_token"),
            "together": ("TOGETHER_API_KEY", "pending_together_key"),
            "fal": ("FAL_KEY", "pending_fal_key"),
        }
        env_key, pending_key = pending_map.get(config.ai_provider, ("API_KEY", "pending_hf_token"))
        with st.container(border=True):
            st.warning(
                f"**`{env_key}` is not configured for {provider_label}.** Paste your key below, "
                "use the left sidebar, or switch **AI Provider** in the sidebar."
            )
            t_col1, t_col2 = st.columns([3, 1])
            with t_col1:
                inline_token = st.text_input(
                    f"Paste {env_key}",
                    type="password",
                    placeholder="Paste your provider API key...",
                    key="inline_hf_token_input",
                ).strip()
            with t_col2:
                st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
                if st.button("Apply Token", key="apply_inline_hf_token", use_container_width=True):
                    if inline_token:
                        st.session_state[pending_key] = inline_token
                        st.rerun()
                    else:
                        st.error("Please paste a valid API key first.")

    # Active Model Info & Optional Override (from verified registry)
    render_section_header("1. Collection, Garment & Textile")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        collection = st.selectbox("A. Collection", options=list(COLLECTIONS), key="form_collection")
        garment_options = get_garments_for_collection(collection)
    with col_b:
        garment_type = st.selectbox("B. Garment Type", options=garment_options, key="form_garment")
    with col_c:
        compat = get_compatible_options(garment_type)
        rec_fabrics = compat["recommended_fabrics"]
        fabric = st.selectbox(
            "C. Fabric",
            options=list(FABRICS),
            help=f"Recommended for {garment_type}: {', '.join(rec_fabrics)}",
            key="form_fabric",
        )
    st.caption(f"Recommended textiles for **{garment_type}**: {', '.join(rec_fabrics)}")

    # Section D: Colours
    render_section_header("2. Colour Palette")
    color_col1, color_col2 = st.columns(2)
    with color_col1:
        primary_color, primary_hex = _render_color_controls("Primary", required=True)
    with color_col2:
        secondary_color, secondary_hex = _render_color_controls("Secondary", required=False)

    # Section E, F, I: Occasion, Style, Pattern
    render_section_header("3. Occasion, Style & Surface Pattern")
    s1, s2, s3 = st.columns(3)
    with s1:
        occasion = st.selectbox("E. Occasion", options=list(OCCASIONS), key="form_occasion")
    with s2:
        fashion_style = st.selectbox("F. Fashion Style", options=list(FASHION_STYLES), key="form_style")
    with s3:
        pattern = st.selectbox("I. Pattern", options=list(PATTERNS), key="form_pattern")

    # Section G, H, J: Dynamic Garment-Specific Construction
    render_section_header("4. Garment Construction & Silhouette")
    c1, c2, c3 = st.columns(3)
    with c1:
        if compat["supports_sleeves"]:
            sleeve_design: Optional[str] = st.selectbox(
                f"G. {compat['sleeve_label']}",
                options=compat["sleeve_options"],
                key=f"form_sleeve_{garment_type}",
            )
        else:
            sleeve_design = None
            st.info(f"Sleeve design is not required for **{garment_type}**.")

    with c2:
        if compat["supports_neck"]:
            neck_design: Optional[str] = st.selectbox(
                f"H. {compat['neck_label']}",
                options=compat["neck_options"],
                key=f"form_neck_{garment_type}",
            )
        else:
            neck_design = None
            st.info(f"Neck design is not required for **{garment_type}**.")

    with c3:
        fit_silhouette = st.selectbox(
            "J. Fit & Silhouette",
            options=compat["fit_options"],
            key=f"form_fit_{garment_type}",
        )

    # Saree-specific dynamic section (never shown for non-Saree garments)
    saree_drape_style: Optional[str] = None
    saree_border_detail: Optional[str] = None
    if compat["supports_saree_details"]:
        st.markdown("**Saree-Specific Styling Options**")
        sr1, sr2 = st.columns(2)
        with sr1:
            saree_drape_style = st.selectbox(
                "Saree Drape Style",
                options=list(SAREE_DRAPE_STYLES),
                key="form_saree_drape",
            )
        with sr2:
            saree_border_detail = st.selectbox(
                "Pallu & Border Detailing",
                options=list(SAREE_BORDER_DETAILS),
                key="form_saree_border",
            )

    # Section K & Presentation
    render_section_header("5. Presentation & Creative Notes")
    p1, p2 = st.columns([1.1, 1.9])
    with p1:
        presentation_mode = st.selectbox(
            "Fashion Presentation",
            options=list(PRESENTATION_MODES.keys()),
            key="form_presentation",
        )
    with p2:
        custom_description = st.text_area(
            "K. Additional Customization",
            max_chars=MAX_CUSTOM_PROMPT_LENGTH,
            height=96,
            placeholder=(
                "e.g., Delicate golden zari embroidery along the neckline and hem, "
                "layered soft pleats, and modern minimalist finishing."
            ),
            key="form_custom_desc",
        )

    # Model & Inference Parameters (strictly capability-aware)
    render_section_header("6. AI Model & Generation Controls")
    model_choices = get_models_for_provider(config.ai_provider)
    if not model_choices:
        model_choices = list(MODEL_REGISTRY.keys())
    if config.active_model_id not in model_choices:
        model_choices.insert(0, config.active_model_id)

    selected_model_id = st.selectbox(
        "Active Pretrained Model",
        options=model_choices,
        index=model_choices.index(config.active_model_id),
        help=f"Models compatible with provider '{config.ai_provider}'.",
        key=f"form_model_select_{config.ai_provider}",
    )
    capabilities = service.get_active_capabilities(override_model_id=selected_model_id)
    st.caption(
        f"**Provider:** `{config.ai_provider}` | **License:** {capabilities.license_name} | "
        f"**Hardware:** {capabilities.hardware_requirement}"
    )

    dim_labels = {f"{w} x {h}": (w, h) for (w, h) in capabilities.supported_dimensions}
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        selected_dim_label = st.selectbox(
            "Image Dimensions",
            options=list(dim_labels.keys()),
            key=f"form_dims_{selected_model_id}",
        )
        width, height = dim_labels[selected_dim_label]
    with g2:
        num_variations = st.selectbox(
            "Variations",
            options=[1, 2, 3, 4],
            index=0,
            key="form_variations",
        )
    with g3:
        if capabilities.supports_num_inference_steps and capabilities.max_steps > capabilities.min_steps:
            num_steps: Optional[int] = st.slider(
                "Inference Steps",
                min_value=capabilities.min_steps,
                max_value=capabilities.max_steps,
                value=capabilities.default_steps,
                key=f"form_steps_{selected_model_id}",
            )
        else:
            num_steps = None
            st.info("Steps managed automatically by provider.")
    with g4:
        seed_mode = st.radio(
            "Seed Mode",
            options=["Random", "Fixed Seed"],
            horizontal=True,
            key="form_seed_mode",
        )
        fixed_seed: Optional[int] = None
        if seed_mode == "Fixed Seed":
            fixed_seed = int(
                st.number_input(
                    "Seed Value",
                    min_value=0,
                    max_value=2_147_483_647,
                    value=42,
                    step=1,
                    key="form_seed_val",
                )
            )

    guidance_scale: Optional[float] = None
    custom_negative_prompt = ""
    if capabilities.supports_guidance_scale or capabilities.supports_negative_prompt:
        adv1, adv2 = st.columns(2)
        with adv1:
            if capabilities.supports_guidance_scale:
                guidance_scale = st.slider(
                    "Guidance Scale",
                    min_value=1.0,
                    max_value=float(capabilities.max_guidance_scale),
                    value=float(capabilities.default_guidance_scale),
                    step=0.5,
                    key=f"form_guidance_{selected_model_id}",
                )
        with adv2:
            if capabilities.supports_negative_prompt:
                custom_negative_prompt = st.text_input(
                    "Negative Prompt Override (optional)",
                    value="",
                    placeholder="Leave blank to use default fashion quality negative prompt",
                    key="form_neg_prompt",
                )
    else:
        st.caption(
            f"`{capabilities.model_id}` is a distilled fast flow model that does not use "
            "classifier-free guidance scale or negative prompts."
        )

    payload: Dict[str, Any] = {
        "collection": collection,
        "garment_type": garment_type,
        "fabric": fabric,
        "primary_color": primary_color,
        "primary_color_hex": primary_hex,
        "secondary_color": secondary_color,
        "secondary_color_hex": secondary_hex,
        "occasion": occasion,
        "fashion_style": fashion_style,
        "sleeve_design": sleeve_design,
        "neck_design": neck_design,
        "pattern": pattern,
        "fit_silhouette": fit_silhouette,
        "presentation_mode": presentation_mode,
        "saree_drape_style": saree_drape_style,
        "saree_border_detail": saree_border_detail,
        "custom_description": custom_description,
        "width": width,
        "height": height,
        "num_inference_steps": num_steps,
        "guidance_scale": guidance_scale,
        "seed": fixed_seed,
        "num_variations": num_variations,
    }

    st.markdown('<div class="sg-divider"></div>', unsafe_allow_html=True)
    btn_col1, btn_col2 = st.columns([1, 1.3])
    with btn_col1:
        preview_clicked = st.button("Preview AI Prompt", use_container_width=True)
    with btn_col2:
        generate_clicked = st.button("Generate Fashion Design", type="primary", use_container_width=True)

    if preview_clicked:
        try:
            built = service.preview_prompt(payload, custom_negative_prompt=custom_negative_prompt)
            st.session_state["previewed_prompt"] = built.positive_prompt
            st.session_state["previewed_negative"] = built.negative_prompt
            st.session_state["previewed_conflicts"] = built.conflicts_resolved
        except ValidationError as exc:
            for err in exc.errors:
                st.error(err)

    if st.session_state.get("previewed_prompt"):
        st.markdown("**Compiled AI Prompt Preview**")
        st.markdown(
            f'<div class="sg-prompt-box">{html.escape(st.session_state["previewed_prompt"])}</div>',
            unsafe_allow_html=True,
        )
        edited_prompt = st.text_area(
            "Optional: Fine-tune prompt before generation",
            value=st.session_state["previewed_prompt"],
            height=90,
            key="edited_prompt_box",
        )
        if capabilities.supports_negative_prompt and st.session_state.get("previewed_negative"):
            with st.expander("View Negative Prompt"):
                st.code(st.session_state["previewed_negative"], language=None)
        for note in st.session_state.get("previewed_conflicts", []):
            st.info(note)
    else:
        edited_prompt = ""

    if generate_clicked:
        progress_bar = st.progress(0, text="Validating fashion specification...")

        def on_progress(step: int, total: int, message: str) -> None:
            pct = int(((step - 1) / max(1, total)) * 90) + 5
            progress_bar.progress(min(95, pct), text=message)

        try:
            with st.spinner("Synthesizing fashion design with AI diffusion model..."):
                result = service.generate_and_save(
                    payload=payload,
                    custom_prompt_override=edited_prompt.strip() or None,
                    custom_negative_prompt=custom_negative_prompt,
                    override_model_id=selected_model_id,
                    progress_callback=on_progress,
                )
            progress_bar.progress(100, text="Design generated and saved successfully!")
            st.session_state["latest_generated_records"] = result.records
            st.session_state["previewed_prompt"] = result.built_prompt.positive_prompt
            st.success(
                f"Generated {len(result.records)} AI fashion design(s) and saved to Gallery & History."
            )
        except ValidationError as exc:
            progress_bar.empty()
            for err in exc.errors:
                st.error(f"Validation Error: {err}")
        except ModelConfigurationError as exc:
            progress_bar.empty()
            st.error(f"**Configuration Error:** {exc}")
        except PaymentRequiredError as exc:
            progress_bar.empty()
            st.error(f"**Insufficient Credits / Payment Required (HTTP 402):** {exc}")
            if exc.remediation:
                st.info(f"**Recommended Next Steps:**\n\n{exc.remediation}")
        except AIProviderError as exc:
            progress_bar.empty()
            st.error(f"**AI Generation Error:** {exc}")
            if exc.remediation:
                st.info(f"**How to fix:**\n\n{exc.remediation}")
        except Exception as exc:
            progress_bar.empty()
            st.error(f"**Unexpected Error:** {exc}")

    latest_records = st.session_state.get("latest_generated_records")
    if latest_records:
        _render_generated_results(latest_records, service)
