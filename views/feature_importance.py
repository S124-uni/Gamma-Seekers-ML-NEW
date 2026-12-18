from math import fsum, isclose, isfinite

import pandas as pd
import streamlit as st

from models.recorded_models import recorded_model
from project_pages import FEATURE_IMPORTANCE
from utils.preprocessing import FEATURE_COLUMNS
from utils.session_dataset import MODEL_RESULT_KEYS, get_model_results, get_session_dataset


def importance_table(model) -> tuple[pd.DataFrame, float]:
    """Check and rank the fitted model's impurity importances in dataset feature order."""
    if tuple(model.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("The fitted model's feature order differs from the shared dataset.")
    values = model.feature_importances_
    if len(values) != len(FEATURE_COLUMNS) or not all(isfinite(value) and value >= 0 for value in values):
        raise ValueError("Expected ten finite, nonnegative feature importances.")
    total = fsum(values)
    if not isclose(total, 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Feature importances sum to {total:.12f}, expected 1.")

    table = pd.DataFrame({"Feature": FEATURE_COLUMNS, "Importance": values * 100})
    table = table.sort_values("Importance", ascending=False, kind="stable").reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))
    return table, total


def show_importance(table: pd.DataFrame, total: float) -> None:
    """Display ranked bars and numeric percentages, highlighting the top three."""
    st.vega_lite_chart(table, {
        "height": 340,
        "mark": {"type": "bar", "cornerRadiusEnd": 4},
        "encoding": {
            "x": {"field": "Importance", "type": "quantitative", "title": "Importance (%)"},
            "y": {"field": "Feature", "type": "nominal", "title": "Feature",
                  "sort": {"field": "Rank", "order": "ascending"}},
            "color": {
                "condition": {"test": "datum.Rank <= 3", "value": "#933C7F"},
                "value": "#B59BD5",
            },
            "tooltip": [
                {"field": "Rank", "type": "ordinal"},
                {"field": "Feature", "type": "nominal"},
                {"field": "Importance", "type": "quantitative", "title": "Importance (%)", "format": ".4f"},
            ],
        },
    }, width="stretch")
    st.write("**Top three:** " + ", ".join(table["Feature"].head(3)))
    display = table.assign(Importance=table["Importance"].map(lambda value: f"{value:.4f}%"))
    st.table(display.set_index("Rank"))
    st.caption(f"Verified total before rounding: {total:.10f} ({total:.2%}).")


def render() -> None:
    """Use a fitted session model or restore the recorded configuration on demand."""
    st.title(FEATURE_IMPORTANCE.title)
    st.write(
        "Feature importance measures normalized impurity reduction across a fitted tree "
        "or forest. It describes how the model uses features and does not establish causation. "
        "Correlated features may share importance."
    )
    dataset = get_session_dataset()
    if dataset is None:
        return

    selected = st.selectbox("Model", [name for name in MODEL_RESULT_KEYS if name.endswith(("Decision Tree", "Random Forest"))])
    result = get_model_results().get(selected)
    fitted = result.model if result is not None else None
    reports = st.session_state.setdefault("feature_importance_reports", {})
    cached = reports.get(selected)
    if cached is None or cached[0] is not fitted:
        try:
            if fitted is None:
                with st.spinner("Fitting the recorded model on the shared training partition…"):
                    estimator = recorded_model(selected).fit(*dataset.training)
            else:
                estimator = fitted
            cached = (fitted, *importance_table(estimator))
        except ValueError as error:
            st.error(f"Could not calculate feature importance. {error}")
            return
        reports[selected] = cached

    if fitted is None:
        st.caption("Calculated from the recorded configuration fitted on the shared training partition.")
    show_importance(cached[1], cached[2])


render()
