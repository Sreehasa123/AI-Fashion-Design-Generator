"""CSS loader and reusable luxury UI HTML components."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable

import streamlit as st

CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "css" / "style.css"


def inject_custom_css() -> None:
    """Inject the custom atelier CSS stylesheet into the Streamlit app."""
    if CSS_PATH.is_file():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_hero(eyebrow: str, title: str, description: str) -> None:
    """Render a luxury editorial hero banner."""
    st.markdown(
        f"""
        <div class="sg-hero">
            <div class="sg-hero-eyebrow">{html.escape(eyebrow)}</div>
            <h1 class="sg-hero-title">{html.escape(title)}</h1>
            <p class="sg-hero-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str) -> None:
    """Render an editorial serif section header."""
    st.markdown(
        f'<div class="sg-section-header">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str) -> None:
    """Render a styled atelier KPI card."""
    st.markdown(
        f"""
        <div class="sg-metric">
            <div class="sg-metric-label">{html.escape(label)}</div>
            <div class="sg-metric-value">{html.escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_card(title: str, body: str) -> None:
    """Render a bordered studio feature card."""
    st.markdown(
        f"""
        <div class="sg-card">
            <div class="sg-card-title">{html.escape(title)}</div>
            <p class="sg-card-body">{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_color_swatch_pill(label: str, hex_code: str = "") -> str:
    """Build safe HTML for a color pill with optional circular swatch."""
    safe_label = html.escape(label)
    if hex_code and hex_code.startswith("#"):
        safe_hex = html.escape(hex_code)
        swatch = f'<span class="sg-swatch" style="background-color:{safe_hex};"></span>'
    else:
        swatch = ""
    return f'<span class="sg-pill">{swatch}{safe_label}</span>'


def render_pills(items: Iterable[str]) -> None:
    """Render a horizontal list of attribute pills."""
    pills_html = "".join(f'<span class="sg-pill">{html.escape(item)}</span>' for item in items if item)
    st.markdown(pills_html, unsafe_allow_html=True)
