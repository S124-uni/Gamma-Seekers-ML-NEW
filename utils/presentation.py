"""Shared presentation helpers for the Streamlit dashboard."""

from html import escape

import streamlit as st


FEATURE_LABELS = {
    "fLength": "Image length",
    "fWidth": "Image width",
    "fSize": "Total recorded light",
    "fConc": "Light in two brightest pixels",
    "fConc1": "Light in brightest pixel",
    "fAsym": "Brightness offset",
    "fM3Long": "Lengthwise light asymmetry",
    "fM3Trans": "Crosswise light asymmetry",
    "fAlpha": "Image orientation angle",
    "fDist": "Distance from camera center",
}

GAMMA_COLOR = "#6449C9"
HADRON_COLOR = "#227787"


def page_header(title, description):
    """Use the same heading hierarchy across workspace pages."""
    st.title(title)
    st.markdown(f'<p class="gs-page-lead">{escape(description)}</p>', unsafe_allow_html=True)


def metric_cards(items):
    """Display real values in a compact grid that reflows on narrow screens."""
    cards = "".join(
        f'<div class="gs-metric"><dt>{escape(str(label))}</dt><dd>{escape(str(value))}</dd>'
        f'<span>{escape(str(note))}</span></div>'
        for label, value, note in items
    )
    st.html(f'<dl class="gs-metrics">{cards}</dl>')


def route_url(slug):
    """Keep presentation links functional under a Streamlit base URL."""
    base = st.get_option("server.baseUrlPath").strip("/")
    return f"/{base}/{slug}" if base else f"/{slug}"
