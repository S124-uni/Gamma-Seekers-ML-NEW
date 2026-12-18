from math import fsum, isclose, isfinite

import pandas as pd
import streamlit as st

from project_pages import FEATURE_IMPORTANCE
from utils.model_storage import load_model
from utils.session_dataset import MODEL_RESULT_KEYS, get_model_results, get_session_dataset


def importance_table(result) -> tuple[pd.DataFrame, float]:
    """Pair scores with the verified feature order before ranking."""
    model = result.model
    metadata = getattr(result, "evaluation", {})
    # Older tree reports only carry feature order on the validated estimator.
    features = tuple(metadata.get("feature_columns", model.feature_names_in_))
    if features != tuple(model.feature_names_in_):
        raise ValueError("The fitted model's feature order differs from its metadata.")
    values = model.feature_importances_
    if len(values) != len(features) or not all(isfinite(value) and value >= 0 for value in values):
        raise ValueError("Expected one finite, nonnegative importance per feature.")
    total = fsum(values)
    # XGBoost normalizes in float32, while scikit-learn trees use float64.
    tolerance = 1e-6 if values.dtype.itemsize == 4 else 1e-9
    if not isclose(total, 1.0, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"Feature importances sum to {total:.12f}, expected 1.")

    table = pd.DataFrame({"Feature": features, "Score": values.astype(float)})
    table["Importance"] = table["Score"] * 100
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
                {"field": "Score", "type": "quantitative", "format": ".6f"},
                {"field": "Importance", "type": "quantitative", "title": "Importance (%)", "format": ".4f"},
            ],
        },
    }, width="stretch")
    st.write("**Top three:** " + ", ".join(table["Feature"].head(3)))
    display = table.assign(
        Score=table["Score"].map("{:.6f}".format),
        Importance=table["Importance"].map("{:.4f}%".format),
    )
    st.table(display.set_index("Rank"))
    st.caption(f"Verified total before rounding: {total:.10f} ({total:.2%}).")


def render() -> None:
    """Use a fitted session model or restore the recorded configuration on demand."""
    st.title(FEATURE_IMPORTANCE.title)
    dataset = get_session_dataset()
    if dataset is None:
        return

    families = ("Decision Tree", "Random Forest", "XGBoost")
    selected = st.selectbox("Model", [name for name in MODEL_RESULT_KEYS if name.endswith(families)])
    if selected.endswith("XGBoost"):
        st.write(
            "**Normalized gain (XGBoost)** measures the average reduction in training loss "
            "from splits using each feature, divided by the sum of these averages across features."
        )
    else:
        st.write("**Normalized impurity reduction** measures how much each feature reduces "
                 "impurity across the fitted tree or forest.")
    st.caption("Correlated features may share importance. These scores do not establish causation.")
    result = get_model_results().get(selected)
    fitted = result.model if result is not None else None
    reports = st.session_state.setdefault("feature_importance_reports", {})
    cached = reports.get(selected)
    if cached is None or cached[0] is not fitted:
        try:
            if fitted is None:
                with st.spinner("Loading the saved model…"):
                    result = load_model(selected, dataset.fingerprint)
            cached = (fitted, *importance_table(result))
        except (OSError, ValueError, EOFError) as error:
            st.error(f"Could not calculate feature importance. {error}")
            return
        reports[selected] = cached

    if fitted is None:
        st.caption("Calculated from the verified saved model.")
    show_importance(cached[1], cached[2])


render()
