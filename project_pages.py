from dataclasses import dataclass

import streamlit as st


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
    "Prediction",
    "prediction",
    "Enter event measurements to see how a trained classifier categorizes an individual event.",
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
