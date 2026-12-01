"""Design Gallery page displaying saved AI-generated fashion designs."""

from __future__ import annotations

import streamlit as st

from backend.database.models import DesignRecord
from backend.services.design_service import DesignService
from backend.utils.fashion_catalog import COLLECTIONS, GARMENT_SPECS, OCCASIONS
from config import AppConfig
from frontend.styles import (
    render_color_swatch_pill,
    render_hero,
    render_section_header,
)


def _format_date(iso_ts: str) -> str:
    """Format ISO timestamp into a clean human-readable label."""
    return iso_ts.replace("T", " ").replace("+00:00", " UTC")


def _render_inspector(record: DesignRecord, service: DesignService) -> None:
    """Render expanded full-image detail inspector for a selected gallery design."""
    render_section_header(f"Design Inspector — {record.garment_type}")
    img_path = service.image_service.resolve_image_path(record.image_path)

    c1, c2 = st.columns([1.35, 1.0])
    with c1:
        if img_path is not None:
            st.image(str(img_path), use_container_width=True)
    with c2:
        st.markdown(f"**Design ID:** `{record.design_id}`")
        st.markdown(f"**Generated:** {_format_date(record.created_at)}")
        st.markdown(f"**Collection:** {record.collection} | **Garment:** {record.garment_type}")
        st.markdown(f"**Fabric:** {record.fabric} | **Pattern:** {record.pattern}")
        st.markdown(f"**Occasion:** {record.occasion} | **Style:** {record.fashion_style}")
        st.markdown(f"**Fit & Silhouette:** {record.fit_silhouette}")
        if record.sleeve_design:
            st.markdown(f"**Sleeves:** {record.sleeve_design}")
        if record.neck_design:
            st.markdown(f"**Neckline:** {record.neck_design}")
        st.markdown(f"**Presentation:** {record.presentation_mode}")
        st.markdown(f"**Model:** `{record.model_id}` (`{record.ai_provider}`)")
        st.markdown(f"**Resolution:** {record.width}x{record.height} | **Seed:** `{record.seed_used}`")

        swatches = render_color_swatch_pill(record.primary_color, record.primary_color_hex)
        if record.secondary_color:
            swatches += render_color_swatch_pill(record.secondary_color, record.secondary_color_hex)
        st.markdown(swatches, unsafe_allow_html=True)

        if record.dominant_colors:
            st.markdown("**Dominant Extracted Colours:**")
            st.markdown(
                "".join(render_color_swatch_pill(c, c) for c in record.dominant_colors),
                unsafe_allow_html=True,
            )

        with st.expander("Generated Prompt"):
            st.write(record.generated_prompt)

        img_bytes = service.image_service.load_image_bytes(record.image_path)
        if img_bytes:
            st.download_button(
                label="Download Full PNG",
                data=img_bytes,
                file_name=f"stylegen_{record.garment_type.lower().replace(' ', '_')}_{record.design_id[:8]}.png",
                mime="image/png",
                type="primary",
                use_container_width=True,
                key=f"gallery_inspector_dl_{record.design_id}",
            )

        if st.button("Close Inspector", use_container_width=True):
            st.session_state.pop("gallery_selected_id", None)
            st.rerun()


def render_gallery_page(config: AppConfig, service: DesignService) -> None:
    """Render the interactive Design Gallery lookbook."""
    render_hero(
        eyebrow="Curated AI Lookbook",
        title="Design Gallery",
        description=(
            "Browse, inspect, filter, download, and manage your saved AI-generated fashion designs."
        ),
    )

    f1, f2, f3, f4 = st.columns([1, 1, 1, 1.3])
    with f1:
        collection_filter = st.selectbox("Collection", options=["All"] + list(COLLECTIONS))
    with f2:
        garment_filter = st.selectbox(
            "Garment Type", options=["All"] + sorted(GARMENT_SPECS.keys())
        )
    with f3:
        occasion_filter = st.selectbox("Occasion", options=["All"] + list(OCCASIONS))
    with f4:
        search_query = st.text_input("Search", placeholder="Fabric, colour, style, notes...")

    designs = service.list_gallery_designs(
        collection=collection_filter,
        garment_type=garment_filter,
        occasion=occasion_filter,
        search_query=search_query,
        limit=120,
    )

    selected_id = st.session_state.get("gallery_selected_id")
    if selected_id:
        match = next((d for d in designs if d.design_id == selected_id), None)
        if match is not None:
            _render_inspector(match, service)
            st.markdown('<div class="sg-divider"></div>', unsafe_allow_html=True)

    if not designs:
        st.info(
            "No saved AI-generated designs match the current filters. "
            "Create a new design in **Create Fashion Design** to populate your lookbook."
        )
        return

    st.caption(f"Showing {len(designs)} saved design(s)")

    cols = st.columns(3)
    for idx, rec in enumerate(designs):
        with cols[idx % 3]:
            img_path = service.image_service.resolve_image_path(rec.image_path)
            if img_path is not None:
                st.image(str(img_path), use_container_width=True)

            st.markdown(f"**{rec.garment_type}** · {rec.collection}")
            st.caption(f"Fabric: {rec.fabric} | Occasion: {rec.occasion}")
            st.caption(f"Created: {_format_date(rec.created_at)}")

            swatches = render_color_swatch_pill(rec.primary_color, rec.primary_color_hex)
            if rec.secondary_color:
                swatches += render_color_swatch_pill(rec.secondary_color, rec.secondary_color_hex)
            st.markdown(swatches, unsafe_allow_html=True)

            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("View", key=f"gal_view_{rec.design_id}", use_container_width=True):
                    st.session_state["gallery_selected_id"] = rec.design_id
                    st.rerun()
            with b2:
                img_bytes = service.image_service.load_image_bytes(rec.image_path)
                if img_bytes:
                    st.download_button(
                        label="PNG",
                        data=img_bytes,
                        file_name=f"stylegen_{rec.garment_type.lower().replace(' ', '_')}_{rec.design_id[:8]}.png",
                        mime="image/png",
                        key=f"gal_dl_{rec.design_id}",
                        use_container_width=True,
                    )
            with b3:
                if st.button("Delete", key=f"gal_del_{rec.design_id}", use_container_width=True):
                    st.session_state["gallery_confirm_delete"] = rec.design_id

            if st.session_state.get("gallery_confirm_delete") == rec.design_id:
                st.warning("Delete this design and its image file?")
                c_yes, c_no = st.columns(2)
                with c_yes:
                    if st.button("Confirm", key=f"gal_yes_{rec.design_id}", type="primary", use_container_width=True):
                        service.delete_design(rec.design_id)
                        st.session_state.pop("gallery_confirm_delete", None)
                        if st.session_state.get("gallery_selected_id") == rec.design_id:
                            st.session_state.pop("gallery_selected_id", None)
                        st.rerun()
                with c_no:
                    if st.button("Cancel", key=f"gal_no_{rec.design_id}", use_container_width=True):
                        st.session_state.pop("gallery_confirm_delete", None)
                        st.rerun()
