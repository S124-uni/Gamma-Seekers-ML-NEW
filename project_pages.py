from dataclasses import dataclass

import streamlit as st


FEATURE_DESCRIPTIONS = {
    "fLength": "Long axis of the image ellipse. It describes how stretched the light pattern is.",
    "fWidth": "Short axis of the image ellipse. It describes how wide the light pattern is.",
    "fSize": "Logarithm of the total recorded light in the camera image.",
    "fConc": "Share of recorded light in the two brightest pixels.",
    "fConc1": "Share of recorded light in the brightest pixel.",
    "fAsym": "Signed distance from the brightest pixel to the image center along its long axis.",
    "fM3Long": "Asymmetry of the light distribution along the long axis, measured using a third moment.",
    "fM3Trans": "Asymmetry of the light distribution across the image, measured using a third moment.",
    "fAlpha": "Angle between the image's long axis and the line from its center to the camera origin.",
    "fDist": "Distance from the center of the light image to the camera origin.",
}


@dataclass(frozen=True)
class ProjectPage:
    """Shared title, URL, and description for a roadmap page."""

    title: str
    slug: str
    description: str

    @property
    def source(self) -> str:
        return f"views/{self.slug.replace('-', '_')}.py"


DATASET_EXPLORATION = ProjectPage(
    "Dataset Exploration",
    "dataset-exploration",
    "Explore the MAGIC dataset, its class balance, and the distributions of its ten features.",
)
MODEL_TRAINING = ProjectPage(
    "Model Training",
    "model-training",
    "Train classifiers to distinguish gamma-ray events from hadron events using telescope measurements.",
)
MODEL_COMPARISON = ProjectPage(
    "Model Comparison",
    "model-comparison",
    "Compare classifiers on held-out data using consistent evaluation metrics.",
)
FEATURE_IMPORTANCE = ProjectPage(
    "Feature Importance",
    "feature-importance",
    "Examine which measurements contribute most to classifier decisions.",
)
PREDICTION = ProjectPage(
    "Model Evaluation",
    "prediction",
    "Administrator diagnostics for the approved model on the historical MAGIC test partition.",
)

ROADMAP = (
    DATASET_EXPLORATION,
    MODEL_TRAINING,
    MODEL_COMPARISON,
    FEATURE_IMPORTANCE,
    PREDICTION,
)


def render_placeholder(page: ProjectPage) -> None:
    """Give upcoming sections a consistent layout and development status."""
    st.title(page.title)
    st.write(page.description)
    with st.container(border=True):
        st.markdown("**In development**")
        st.write("This section will be implemented in a future phase.")
