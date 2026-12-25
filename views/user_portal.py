"""Public classification of a single event with the approved saved model."""

from html import escape
from math import isfinite

import pandas as pd
import streamlit as st
from xgboost.core import XGBoostError

from project_pages import FEATURE_DESCRIPTIONS
from utils.model_evaluation import CLASS_NAMES, probability_table
from utils.model_registry import show_approved_model
from utils.preprocessing import FEATURE_COLUMNS, TARGET_ENCODING
from utils.presentation import FEATURE_LABELS, page_header
from utils.session_dataset import get_session_dataset


MEASUREMENT_GROUPS = {
    "Image shape": ("fLength", "fWidth", "fM3Long", "fM3Trans"),
    "Brightness": ("fSize", "fConc", "fConc1", "fAsym"),
    "Position and orientation": ("fAlpha", "fDist"),
}


def clear_manual_result():
    """An edit removes the known label and any result for the previous measurements."""
    st.session_state.pop("public_example_class", None)
    st.session_state.pop("public_prediction_result", None)


def manual_event(values, order):
    """Validate the public form before constructing the model input."""
    if any(values[feature] is None or not isfinite(values[feature]) for feature in order):
        raise ValueError("Enter a finite number for each of the ten measurements.")
    return pd.DataFrame([values], columns=order)


def show_manual_prediction(record, dataset):
    model = record.model
    order = tuple(model.feature_names_in_)
    if len(order) != len(FEATURE_COLUMNS) or set(order) != set(FEATURE_COLUMNS):
        st.error("The approved model is not compatible with the ten-measurement form.")
        return

    state = st.session_state
    identity = (dataset.fingerprint, record.result.metadata_digest)
    if state.get("public_prediction_scope") != identity:
        clear_manual_result()
        state.pop("public_example_index", None)
        for feature in order:
            state.pop(f"public_measurement_{feature}", None)
        state["public_prediction_scope"] = identity

    x_train, y_train = dataset.training
    entry, feedback = st.columns([1.55, 1], gap="medium")
    with entry, st.container(border=True, key="gs_panel_event"):
        st.subheader("Event measurements")
        if st.button("Load Training Example", icon=":material/science:"):
            available = x_train.index
            previous = state.get("public_example_index")
            if len(available) > 1:
                available = available[available != previous]
            index = available.to_series().sample(n=1).iloc[0]
            clear_manual_result()
            for feature in order:
                state[f"public_measurement_{feature}"] = float(x_train.at[index, feature])
            state["public_example_index"] = index
            state["public_example_class"] = int(y_train.at[index])

        actual = state.get("public_example_class")
        if actual is not None:
            st.caption(f"Actual class of the training example: {CLASS_NAMES[actual]}")
        values = {}
        for label, features in MEASUREMENT_GROUPS.items():
            st.html(f'<h3 class="gs-field-group">{escape(label)}</h3>')
            columns = st.columns(2)
            for position, feature in enumerate(features):
                values[feature] = columns[position % len(columns)].number_input(
                    FEATURE_LABELS[feature], step=0.0001, format="%.8f",
                    key=f"public_measurement_{feature}", help=f"{feature} · {FEATURE_DESCRIPTIONS[feature]}",
                    on_change=clear_manual_result,
                )

        if st.button("Predict Event", type="primary", icon=":material/online_prediction:", width="stretch"):
            state.pop("public_prediction_result", None)
            try:
                event = manual_event(values, order)
            except ValueError as error:
                st.error(str(error))
                return
            try:
                with st.spinner("Classifying the event…"):
                    predicted = int(model.predict(event)[0])
                    probabilities = probability_table(model, event)
            except (ValueError, OverflowError, XGBoostError):
                st.error("The model could not classify these measurements. Check the values and try again.")
                return
            state["public_prediction_result"] = (predicted, probabilities)

    with feedback, st.container(border=True, key="gs_panel_result"):
        st.subheader("Prediction result")
        show_prediction_result(state.get("public_prediction_result"), actual)
        st.caption(f"Model in use · {record.name}")


def show_prediction_result(result, actual):
    """Present the saved prediction with accessible numerical probabilities."""
    if result is None:
        st.html('<div class="gs-result-placeholder"><strong>No prediction yet</strong>'
                '<p>Load an example or enter measurements, then choose Predict Event.</p></div>')
        return
    predicted, probabilities = result
    st.success(f"Predicted class: {CLASS_NAMES[predicted]}", icon=":material/task_alt:")
    if predicted == TARGET_ENCODING["g"]:
        st.write("The measurements resemble a candidate gamma-ray signal.")
    else:
        st.write("The measurements resemble a background event from a hadronic shower.")
    if probabilities is not None:
        st.markdown("**Estimated probability**")
        for label, value in probabilities["Estimated probability"].items():
            number = float(value.rstrip("%"))
            color = "gs-gamma" if label == "Gamma" else "gs-hadron"
            st.html(
                f'<div class="gs-probability {color}"><div><strong>{escape(label)}</strong><span>{escape(value)}</span></div>'
                f'<progress aria-label="{escape(label)} estimated probability" max="100" value="{number}"></progress></div>'
            )
        st.caption("Model estimates for a simulated event.")
        with st.expander("Numerical probabilities"):
            st.table(probabilities)
    if actual is not None:
        st.write("The prediction matches the example’s actual class." if predicted == actual
                 else "The prediction differs from the example’s actual class.")

def render():
    page_header("User Portal", "Classify one telescope event. Try a labeled example or enter your own measurements.")
    st.markdown("**Gamma (candidate signal)** · **Hadron (background)**")
    dataset = get_session_dataset()
    if dataset is None:
        return
    record = show_approved_model(dataset, public=True)
    if record is None:
        st.info("Public prediction opens after an administrator activates the verified CV winner.")
    else:
        show_manual_prediction(record, dataset)
    with st.expander("Explore the data and model"):
        st.page_link("views/dataset_exploration.py", label="Explore the MAGIC dataset", icon=":material/database:")
        st.page_link("views/model_comparison.py", label="Compare the models", icon=":material/leaderboard:")
        st.page_link("views/feature_importance.py", label="See which measurements matter most", icon=":material/bar_chart:")


if __name__ == "__main__":
    render()
