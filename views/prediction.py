"""Administrator-only diagnostics on the historical test partition."""

import pandas as pd
import plotly.express as px
import streamlit as st

from project_pages import PREDICTION
from utils.access import is_admin, require_admin
from utils.model_evaluation import CLASS_NAMES, classification_metrics, confusion_table, probability_table, report_table
from utils.model_registry import show_approved_model
from utils.preprocessing import TARGET_ENCODING
from utils.presentation import metric_cards, page_header
from utils.session_dataset import Partition, get_session_dataset
from views.model_comparison import show_roc_chart


def evaluate_test_set(model, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Score held-out measurements in fitted order and use labels only for scoring."""
    require_admin()
    return classification_metrics(y_test, model.predict(x_test.loc[:, model.feature_names_in_]))


def show_test_report(evaluation: dict) -> None:
    report = evaluation["report"]
    metric_cards((
        ("Test accuracy", f"{evaluation['accuracy']:.2%}", "Historical test partition"),
        ("Macro F1", f"{report['macro avg']['f1-score']:.4f}", "Equal weight for both classes"),
        ("Correct predictions", f"{evaluation['correct']:,}", "Matched the recorded class"),
        ("Incorrect predictions", f"{evaluation['incorrect']:,}", "Differed from the recorded class"),
    ))
    with st.expander("Confusion matrix and classification report"):
        matrix = confusion_table(evaluation)
        figure = px.imshow(matrix, text_auto=True, color_continuous_scale=["#f4efff", "#6449c9"],
                           labels={"x": "Predicted class", "y": "Actual class", "color": "Events"},
                           aspect="auto")
        figure.update_layout(height=290, margin={"l": 12, "r": 12, "t": 9, "b": 14})
        st.plotly_chart(figure, width="stretch", config={"displaylogo": False})
        st.table(matrix)
        st.markdown("**Classification report**")
        st.table(report_table(evaluation))


def show_test_sample(model, test: Partition) -> None:
    require_admin()
    st.subheader("Inspect a held-out event")
    x_test, y_test = test
    state = st.session_state
    gamma, hadron = st.columns(2)
    requested = None
    if gamma.button("Random Gamma Sample", icon=":material/shuffle:"):
        requested = TARGET_ENCODING["g"]
    if hadron.button("Random Hadron Sample", icon=":material/shuffle:"):
        requested = TARGET_ENCODING["h"]
    if requested is not None:
        event = x_test.loc[y_test.eq(requested)].sample(n=1)
        state["prediction_test_sample"] = (event, int(y_test.at[event.index[0]]))
        state.pop("prediction_test_result", None)

    sample = state.get("prediction_test_sample")
    if sample is None:
        st.caption("Choose a Gamma or Hadron event to compare its known label with the prediction.")
        return
    event, actual = sample
    event = event.loc[:, model.feature_names_in_]
    st.write(f"**Actual class:** {CLASS_NAMES[actual]}")
    with st.expander("Event measurements"):
        st.table(event.T.rename(columns={event.index[0]: "Measurement"}))
    if st.button("Predict Event", key="predict_test_event", type="primary"):
        state["prediction_test_result"] = (int(model.predict(event)[0]), probability_table(model, event))
    result = state.get("prediction_test_result")
    if result is not None:
        predicted, probabilities = result
        st.write(f"**Predicted class:** {CLASS_NAMES[predicted]}")
        if predicted == actual:
            st.success("Correct prediction")
        else:
            st.warning("The prediction differs from the recorded class.")
        if probabilities is not None:
            st.table(probabilities)


def render():
    page_header(PREDICTION.title, "Inspect recorded events and historical test performance for the approved model.")
    if not is_admin():
        with st.container(border=True, key="gs_panel_evaluation_gate"):
            st.info("Historical test diagnostics require administrator access.", icon=":material/lock:")
            st.page_link("views/user_portal.py", label="Classify a single event in User Portal", icon=":material/online_prediction:")
            st.page_link("views/admin_portal.py", label="Open Admin Portal", icon=":material/admin_panel_settings:")
        return
    dataset = get_session_dataset()
    if dataset is None:
        return
    record = show_approved_model(dataset)
    if record is None:
        st.info("Activate the verified CV winner in Admin Portal to inspect its historical diagnostics.")
        st.page_link("views/admin_portal.py", label="Open Admin Portal")
        return

    identity = (dataset.fingerprint, record.result.metadata_digest)
    state = st.session_state
    if state.get("prediction_test_scope") != identity:
        for key in ("prediction_test_sample", "prediction_test_result", "prediction_model_reports"):
            state.pop(key, None)
        state["prediction_test_scope"] = identity

    st.caption(f"Approved model · {record.name} · {record.version}")
    with st.container(border=True, key="gs_panel_sample"):
        show_test_sample(record.model, dataset.test)
    st.subheader("Full test-set evaluation")
    st.caption("This previously evaluated partition is a historical benchmark. Training CV determined model selection.")
    if st.button("Evaluate Full Test Set", type="primary", icon=":material/analytics:"):
        try:
            with st.spinner("Scoring the historical test partition…"):
                state["prediction_model_reports"] = evaluate_test_set(record.model, *dataset.test)
        except (OSError, ValueError) as error:
            st.error(f"Could not evaluate the test partition. {error}")
    report = state.get("prediction_model_reports")
    st.caption("Recalculated from the approved fitted model." if report is not None else record.test_source)
    show_test_report(report if report is not None else record.test)
    with st.expander("Historical ROC curve"):
        show_roc_chart({record.name: record.roc}, key="evaluation-roc")


if __name__ == "__main__":
    render()
