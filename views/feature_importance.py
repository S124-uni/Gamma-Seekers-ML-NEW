from math import fsum, isclose, isfinite

import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, recall_score
from sklearn.naive_bayes import GaussianNB

from models.naive_bayes import (
    GAUSSIAN_NB_ALL_BASELINE_NAME,
    GAUSSIAN_NB_ALL_NAME,
    GAUSSIAN_NB_SELECTED_BASELINE_NAME,
    GAUSSIAN_NB_SELECTED_NAME,
)
from project_pages import FEATURE_IMPORTANCE
from models.recorded_models import recorded_feature_columns
from utils.model_storage import load_model
from utils.session_dataset import MODEL_RESULT_KEYS, get_model_results, get_session_dataset


GAUSSIAN_NB_DISPLAY_NAMES = {
    "GaussianNB Baseline (10 Features)": GAUSSIAN_NB_ALL_BASELINE_NAME,
    "GaussianNB Baseline (7 Features)": GAUSSIAN_NB_SELECTED_BASELINE_NAME,
    "GaussianNB Tuned (10 Features)": GAUSSIAN_NB_ALL_NAME,
    "GaussianNB Tuned (7 Features)": GAUSSIAN_NB_SELECTED_NAME,
}
GAUSSIAN_NB_CONFIGURATIONS = set(GAUSSIAN_NB_DISPLAY_NAMES.values())
PERMUTATION_REPEATS = 30
PERMUTATION_RANDOM_STATE = 42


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


def gaussian_nb_importance_table(
    result, model_name: str, test_features: pd.DataFrame, test_target
) -> pd.DataFrame:
    """Calculate held-out permutation importance in the estimator's recorded feature order."""
    model = result.model
    if not isinstance(model, GaussianNB):
        raise ValueError(f"{model_name} is not a fitted GaussianNB estimator.")
    metadata = getattr(result, "evaluation", {})
    result_features = getattr(result, "feature_columns", None)
    metadata_features = metadata.get("feature_columns")
    if result_features is not None and metadata_features is not None:
        if tuple(result_features) != tuple(metadata_features):
            raise ValueError("The GaussianNB result and metadata feature orders differ.")
    recorded_features = result_features if result_features is not None else metadata_features
    if not recorded_features:
        raise ValueError("The GaussianNB result does not record its feature order.")

    feature_columns = tuple(recorded_features)
    model_features = tuple(getattr(model, "feature_names_in_", ()))
    if feature_columns != model_features:
        raise ValueError("The GaussianNB feature order differs from the fitted estimator.")
    if feature_columns != recorded_feature_columns(model_name):
        raise ValueError(f"{model_name} has the wrong feature subset or order.")
    if len(set(feature_columns)) != len(feature_columns) or not set(feature_columns).issubset(test_features.columns):
        raise ValueError("The GaussianNB feature order is invalid for the held-out test data.")

    ordered_test_features = test_features.loc[:, list(feature_columns)]
    scores = permutation_importance(
        model,
        ordered_test_features,
        test_target,
        scoring={
            "gamma_recall": make_scorer(recall_score, pos_label=0),
            "macro_f1": "f1_macro",
        },
        n_repeats=PERMUTATION_REPEATS,
        random_state=PERMUTATION_RANDOM_STATE,
        n_jobs=1,
    )
    table = pd.DataFrame({
        "Feature": feature_columns,
        "Gamma Recall Mean": scores["gamma_recall"].importances_mean,
        "Gamma Recall SD": scores["gamma_recall"].importances_std,
        "Macro F1 Mean": scores["macro_f1"].importances_mean,
        "Macro F1 SD": scores["macro_f1"].importances_std,
    })
    table = table.sort_values("Macro F1 Mean", ascending=False, kind="stable").reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))
    return table


def show_gaussian_nb_importance(table: pd.DataFrame) -> None:
    """Display held-out score decreases without normalizing them into percentages."""
    st.write(
        "Permutation importance measures how much the selected evaluation score decreases "
        "when one feature is shuffled in the held-out test data. Values may be negative "
        "and do not sum to 100%; these results are for interpretation, not feature selection or tuning."
    )
    chart_columns = st.columns(2)
    for column, metric, mean_field, sd_field in (
        (chart_columns[0], "Gamma Recall (Gamma = 0)", "Gamma Recall Mean", "Gamma Recall SD"),
        (chart_columns[1], "Macro F1", "Macro F1 Mean", "Macro F1 SD"),
    ):
        with column:
            st.markdown(f"**{metric}**")
            st.vega_lite_chart(table, {
                "height": 340,
                "mark": {"type": "bar", "cornerRadiusEnd": 4},
                "encoding": {
                    "x": {"field": mean_field, "type": "quantitative", "title": "Mean score decrease"},
                    "y": {"field": "Feature", "type": "nominal", "title": "Feature",
                          "sort": {"field": "Rank", "order": "ascending"}},
                    "color": {
                        "condition": {"test": "datum.Rank <= 3", "value": "#933C7F"},
                        "value": "#B59BD5",
                    },
                    "tooltip": [
                        {"field": "Rank", "type": "ordinal"},
                        {"field": "Feature", "type": "nominal"},
                        {"field": mean_field, "type": "quantitative", "title": "Mean score decrease", "format": ".6f"},
                        {"field": sd_field, "type": "quantitative", "title": "Standard deviation", "format": ".6f"},
                    ],
                },
            }, width="stretch")

    display = table.assign(**{
        "Gamma Recall Mean": table["Gamma Recall Mean"].map("{:+.6f}".format),
        "Gamma Recall SD": table["Gamma Recall SD"].map("{:.6f}".format),
        "Macro F1 Mean": table["Macro F1 Mean"].map("{:+.6f}".format),
        "Macro F1 SD": table["Macro F1 SD"].map("{:.6f}".format),
    })
    st.write("**Top three by Macro F1 importance:** " + ", ".join(table["Feature"].head(3)))
    st.table(display.set_index("Rank"))
    st.caption(
        f"Permutation repeats: {PERMUTATION_REPEATS}; fixed random seed: {PERMUTATION_RANDOM_STATE}. "
        "Importance is the baseline score minus the score after shuffling."
    )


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
    model_options = [
        name for name in MODEL_RESULT_KEYS
        if name.endswith(families)
    ]
    model_options.extend(GAUSSIAN_NB_DISPLAY_NAMES)
    selected_option = st.selectbox("Model", model_options)
    selected = GAUSSIAN_NB_DISPLAY_NAMES.get(selected_option, selected_option)
    display_name = selected_option
    is_gaussian_nb = selected in GAUSSIAN_NB_CONFIGURATIONS
    if not is_gaussian_nb:
        if selected.endswith("XGBoost"):
            st.write(
                "**Normalized gain (XGBoost)** measures the average reduction in training loss "
                "from splits using each feature, divided by the sum of these averages across features."
            )
        else:
            st.write("**Normalized impurity reduction** measures how much each feature reduces "
                     "impurity across the fitted tree or forest.")
        st.caption("Correlated features may share importance. These scores do not establish causation.")
    if is_gaussian_nb:
        # A freshly fitted session model takes precedence over a loaded copy.
        session_result = st.session_state.get(MODEL_RESULT_KEYS[selected])
        result = session_result
        using_session_model = session_result is not None
        if result is None:
            result = st.session_state.get("loaded_model_results", {}).get(selected)
    else:
        result = get_model_results().get(selected)
    fitted = result.model if result is not None else None
    reports = st.session_state.setdefault("feature_importance_reports", {})
    cached = reports.get(selected)

    if is_gaussian_nb:
        if result is not None:
            if (
                cached is None
                or len(cached) != 3
                or cached[0] is not fitted
                or cached[1] != dataset.fingerprint
            ):
                try:
                    test_features, test_target = dataset.test
                    cached = (
                        fitted,
                        dataset.fingerprint,
                        gaussian_nb_importance_table(result, selected, test_features, test_target),
                    )
                    reports[selected] = cached
                except (OSError, ValueError, EOFError) as error:
                    st.error(f"Could not calculate permutation importance for {display_name}. {error}")
                    return
        elif cached is None or len(cached) != 3 or cached[1] != dataset.fingerprint:
            try:
                with st.spinner("Loading the saved Gaussian Naive Bayes model…"):
                    result = load_model(selected, dataset.fingerprint)
                fitted = result.model
                test_features, test_target = dataset.test
                cached = (
                    fitted,
                    dataset.fingerprint,
                    gaussian_nb_importance_table(result, selected, test_features, test_target),
                )
                reports[selected] = cached
            except (OSError, ValueError, EOFError) as error:
                st.error(
                    f"Could not load or calculate importance for {display_name} "
                    f"(result key: {selected}). {error}"
                )
                return

        if using_session_model:
            st.caption(f"Using the fitted session model: {display_name}.")
        else:
            st.caption(f"Calculated from the verified saved model: {display_name}.")
        show_gaussian_nb_importance(cached[2])
        return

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
