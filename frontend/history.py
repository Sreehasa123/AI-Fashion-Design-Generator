"""Design History page showing full generation audit logs and metadata."""

from __future__ import annotations

import html

import streamlit as st

from backend.services.design_service import DesignService
from config import AppConfig
from frontend.styles import render_hero, render_metric_card


def render_history_page(config: AppConfig, service: DesignService) -> None:
    """Render the complete generation history audit page."""
    render_hero(
        eyebrow="Generation Ledger & Reproducibility",
        title="Design History",
        description=(
            "Inspect complete generation logs including unique design IDs, timestamps, user "
            "selections, compiled prompts, AI providers, model identifiers, and image file paths."
        ),
    )

    counts = service.repository.count_by_status()
    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card("Total Attempts", str(counts.get("success", 0) + counts.get("failed", 0)))
    with m2:
        render_metric_card("Successful Designs", str(counts.get("success", 0)))
    with m3:
        render_metric_card("Failed Attempts", str(counts.get("failed", 0)))

    status_filter = st.radio(
        "Filter by Status",
        options=["All", "Success", "Failed"],
        horizontal=True,
    )

    records = service.list_history_records(status_filter=status_filter, limit=200)
    if not records:
        st.info("No generation history entries recorded yet.")
        return

    for rec in records:
        badge_cls = "sg-pill-success" if rec.status == "success" else "sg-pill-failed"
        badge_txt = "SUCCESS" if rec.status == "success" else "FAILED"
        ts_clean = rec.created_at.replace("T", " ").replace("+00:00", " UTC")

        header = (
            f"{rec.garment_type} ({rec.collection}) · {rec.fabric} · "
            f"{ts_clean} · [{badge_txt}]"
        )
        with st.expander(header, expanded=False):
            st.markdown(
                f'<span class="sg-pill {badge_cls}">{badge_txt}</span>'
                f'<span class="sg-pill">ID: {html.escape(rec.design_id)}</span>'
                f'<span class="sg-pill">Provider: {html.escape(rec.ai_provider)}</span>'
                f'<span class="sg-pill">Model: {html.escape(rec.model_id)}</span>',
                unsafe_allow_html=True,
            )

            col_left, col_right = st.columns([1.4, 1.0])
            with col_left:
                st.write(f"**Timestamp:** {ts_clean}")
                st.write(
                    f"**Selections:** {rec.collection} | {rec.garment_type} | {rec.fabric} | "
                    f"Primary: {rec.primary_color}"
                    + (f" | Secondary: {rec.secondary_color}" if rec.secondary_color else "")
                )
                st.write(
                    f"**Styling:** Occasion: {rec.occasion} | Style: {rec.fashion_style} | "
                    f"Pattern: {rec.pattern} | Fit: {rec.fit_silhouette}"
                )
                if rec.sleeve_design or rec.neck_design:
                    st.write(
                        f"**Construction:** Sleeves: {rec.sleeve_design or 'N/A'} | "
                        f"Neck: {rec.neck_design or 'N/A'}"
                    )
                if rec.saree_drape_style or rec.saree_border_detail:
                    st.write(
                        f"**Saree Details:** {rec.saree_drape_style or '-'} | "
                        f"{rec.saree_border_detail or '-'}"
                    )
                st.write(f"**Presentation:** {rec.presentation_mode}")
                st.write(
                    f"**Parameters:** {rec.width}x{rec.height} | Steps: {rec.num_inference_steps or 'default'} | "
                    f"Seed: {rec.seed_used or 'N/A'} | Elapsed: {rec.elapsed_seconds}s"
                )
                st.write(f"**Image Location:** `{rec.image_path or 'Not saved (generation failed)'}`")
                st.markdown("**Generated Prompt:**")
                st.code(rec.generated_prompt, language=None)
                if rec.error_message:
                    st.error(f"Failure Reason: {rec.error_message}")

            with col_right:
                if rec.status == "success" and rec.image_path:
                    resolved = service.image_service.resolve_image_path(rec.image_path)
                    if resolved is not None:
                        st.image(str(resolved), use_container_width=True)
                        img_bytes = service.image_service.load_image_bytes(rec.image_path)
                        if img_bytes:
                            st.download_button(
                                label="Download PNG",
                                data=img_bytes,
                                file_name=f"stylegen_{rec.garment_type.lower().replace(' ', '_')}_{rec.design_id[:8]}.png",
                                mime="image/png",
                                key=f"hist_dl_{rec.design_id}",
                                use_container_width=True,
                            )
                    else:
                        st.warning("Image file is no longer present on disk.")
                else:
                    st.info("No image stored for failed generation attempts.")
