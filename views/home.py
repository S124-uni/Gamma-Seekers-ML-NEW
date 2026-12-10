from html import escape
from textwrap import dedent

import streamlit as st

from project_pages import ROADMAP

STATISTICS = (
    ("19,020", "Original events"),
    ("10", "Features"),
    ("5", "Planned ML models"),
)

def render_hero() -> str:
    """Return the project branding and introduction."""
    return dedent("""\
        <header class="gs-hero">
            <p class="gs-brand">Gamma Seekers</p>
            <h1>Uncover the Invisible Universe.</h1>
            <p class="gs-intro">Ground-based gamma-ray telescopes record flashes of light from particle showers in the atmosphere. Gamma Seekers is a university machine learning project exploring how simulated telescope measurements in the MAGIC Gamma Telescope dataset can help distinguish gamma-ray events from the hadronic background.</p>
        </header>
    """)


def render_statistics() -> str:
    """Return dataset counts and the planned model count."""
    cards = "".join(
        f'<div class="gs-stat"><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>'
        for value, label in STATISTICS
    )
    return f'<dl class="gs-stats" aria-label="Project at a glance">{cards}</dl>'


def render_project_sections() -> str:
    """Link each roadmap card to its registered Streamlit route."""
    base_path = st.get_option("server.baseUrlPath").strip("/")
    prefix = f"/{base_path}" if base_path else ""
    cards = "".join(
        f'<a class="gs-card" href="{escape(prefix)}/{page.slug}">'
        f'<h3>{escape(page.title)}</h3><p>{escape(page.description)}</p></a>'
        for page in ROADMAP
    )
    return (
        '<section class="gs-scope" aria-labelledby="gs-scope-title">'
        '<h2 id="gs-scope-title">Project roadmap</h2>'
        f'<div class="gs-grid">{cards}</div></section>'
    )


def render_footer() -> str:
    """Return the academic footer and dataset attribution."""
    return dedent("""\
        <footer class="gs-footer">
            <p><strong>Gamma Seekers</strong> · University machine learning project</p>
            <p><a href="https://archive.ics.uci.edu/dataset/159/magic%2Bgamma%2Btelescope">Bock (2004) · MAGIC Gamma Telescope · UCI Machine Learning Repository</a></p>
        </footer>
    """)


def render() -> None:
    """Assemble and display the homepage."""
    st.html(
        '<div class="gs-home">'
        f'{render_hero()}{render_statistics()}{render_project_sections()}'
        f'{render_footer()}</div>'
    )


render()
