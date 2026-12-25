"""Overview and primary entry points for the Gamma Seekers dashboard."""

from base64 import b64encode
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.model_registry import REVIEWED_MODEL_NAMES
from utils.preprocessing import DATA_PATH, FEATURE_COLUMNS
from utils.presentation import metric_cards, route_url
from utils.session_dataset import get_session_dataset


PHOTO = Path(__file__).resolve().parents[1] / "assets" / "magic-at-night.jpg"
PHOTO_CREDIT = "https://commons.wikimedia.org/wiki/File:The_MAGIC_Telescope_at_night.jpg"
DATA_SOURCE = "https://archive.ics.uci.edu/dataset/159/magic%2Bgamma%2Btelescope"
SHORTCUTS = (
    ("dataset-exploration", "Dataset Exploration", "Explore class balance and telescope measurements."),
    ("model-comparison", "Model Comparison", "See how the reviewed classifiers performed."),
    ("feature-importance", "Feature Importance", "Find the measurements the selected model relies on."),
)


@st.cache_data(show_spinner=False)
def original_record_count(fingerprint):
    """Read the source row count only when its reviewed dataset version changes."""
    return len(pd.read_csv(DATA_PATH, usecols=["class"]))


def render_hero():
    photo = ""
    if PHOTO.is_file():
        uri = b64encode(PHOTO.read_bytes()).decode("ascii")
        photo = (
            f'<figure class="gs-hero-photo"><img src="data:image/jpeg;base64,{uri}" '
            'alt="The MAGIC telescope illuminated at night on La Palma" width="1023" height="682">'
            '<figcaption><strong>MAGIC Telescope</strong><span>Roque de los Muchachos · La Palma</span>'
            f'<a href="{PHOTO_CREDIT}">The MAGIC Telescope at night by Robert Wagner</a>'
            '</figcaption></figure>'
        )
    st.html(f"""
        <section class="gs-hero {'gs-hero-with-image' if photo else ''}" aria-labelledby="gs-hero-title">
          <div class="gs-hero-content">
            <span class="gs-hero-context">MAGIC Gamma Telescope</span>
            <h1 id="gs-hero-title">Uncover the<br class="gs-hero-break"> Invisible Universe.</h1>
            <p>Classify a simulated telescope event as a candidate gamma signal or hadron background.</p>
            <div class="gs-actions">
              <a class="gs-action gs-action-primary" href="{escape(route_url('user-portal'))}">Start Prediction <span aria-hidden="true">→</span></a>
              <a class="gs-action gs-action-secondary" href="{escape(route_url('dataset-exploration'))}">Explore dataset</a>
            </div>
          </div>
          {photo}
        </section>
    """)


def render_workflow():
    st.html("""
        <section class="gs-home-section" aria-labelledby="gs-workflow">
          <h2 id="gs-workflow">How classification works</h2>
          <ol class="gs-workflow">
            <li><strong>Enter measurements</strong><p>Use a labeled example or enter ten values from a telescope image.</p></li>
            <li><strong>Run the approved model</strong><p>The saved classifier evaluates the measurements together.</p></li>
            <li><strong>Read the result</strong><p>See Gamma or Hadron and the estimated probabilities when available.</p></li>
          </ol>
        </section>
    """)


def render_shortcuts():
    links = "".join(
        f'<a class="gs-shortcut" href="{escape(route_url(slug))}">'
        f'<span aria-hidden="true">↗</span><strong>{escape(title)}</strong><p>{escape(description)}</p></a>'
        for slug, title, description in SHORTCUTS
    )
    st.html('<section class="gs-home-section" aria-labelledby="gs-explore">'
            '<h2 id="gs-explore">Explore the workspace</h2>'
            f'<div class="gs-shortcuts">{links}</div></section>')


def render():
    render_hero()
    dataset = get_session_dataset()
    if dataset is not None:
        metric_cards((
            ("Original events", f"{original_record_count(dataset.fingerprint):,}", "Simulated MAGIC observations"),
            ("Cleaned events", f"{len(dataset.training[1]) + len(dataset.test[1]):,}", "After duplicate removal"),
            ("Input features", len(FEATURE_COLUMNS), "Numerical image measurements"),
            ("Reviewed configurations", len(REVIEWED_MODEL_NAMES), "Baseline and tuned models"),
        ))
    render_workflow()
    render_shortcuts()
    st.html('<footer class="gs-footer"><strong>Gamma Seekers</strong><span>University machine learning project</span>'
            f'<a href="{DATA_SOURCE}">MAGIC dataset · UCI Machine Learning Repository</a></footer>')


render()
