import pandas as pd
import streamlit as st

from models.recorded_models import recorded_feature_columns, recorded_model
from project_pages import MODEL_COMPARISON
from utils.model_evaluation import roc_metrics
from utils.model_storage import SavedModelResult
from utils.session_dataset import MODEL_RESULT_KEYS, DatasetSplit, get_model_results, get_session_dataset


def show_existing_results(results: dict) -> None:
    """Display CV results and available classification reports for session models."""
    if not results:
        st.info("Train a model to start comparing results.")
        st.page_link("views/model_training.py", label="Go to Model Training")
        return

    st.subheader("Cross-validation and training")
    fields = {
        "Mean CV Accuracy": ("accuracy_mean", ".2%"),
        "Mean CV Macro F1": ("macro_f1_mean", ".4f"),
        "Training accuracy": ("training_accuracy", ".2%"),
        "Training duration (s)": ("duration_seconds", ".3f"),
    }
    columns = {}
    for name, result in results.items():
        scores = result.evaluation if isinstance(result, SavedModelResult) else vars(result) | {
            "accuracy_mean": result.accuracy_mean, "macro_f1_mean": result.macro_f1_mean,
        }
        columns[name] = {
            title: format(scores[field], spec) if field in scores else "Unavailable"
            for title, (field, spec) in fields.items()
        }
    st.table(pd.DataFrame(columns))
    if any(
        isinstance(result, SavedModelResult) and "fixed_configuration_cv_and_refit_seconds" in result.evaluation
        for result in results.values()
    ):
        st.caption("Submission tuned models report fixed-configuration CV. Original grid-search results are documented separately.")
    st.subheader("Held-out test results")
    cached = st.session_state.get("prediction_model_reports", {})
    rows = {}
    for name, result in results.items():
        entry = cached.get(name)
        if entry is not None and entry[0] is result.model:
            report = entry[1]
            rows[name] = {
                "Test Accuracy": f"{report['accuracy']:.2%}",
                "Test Macro F1": f"{report['report']['macro avg']['f1-score']:.4f}",
                "Correct": f"{report['correct']:,}",
                "Incorrect": f"{report['incorrect']:,}",
            }
    if rows:
        st.table(pd.DataFrame(rows))
    if len(rows) < len(results):
        st.caption("Use Evaluate Full Test Set on Prediction to score the remaining fitted models.")
    st.page_link("views/prediction.py", label="Go to Prediction")


def show_roc_chart(curves: dict) -> None:
    """Plot model curves and the diagonal reference with their own legend entries."""
    reference = "Random classifier"
    labels = [f"{name} (AUC {curve['auc']:.4f})" for name, curve in curves.items()]
    frames = [
        pd.DataFrame({
            "FPR": curve["fpr"], "TPR": curve["tpr"],
            "Order": range(len(curve["fpr"])), "Curve": label, "Style": "Model",
        })
        for label, curve in zip(labels, curves.values())
    ]
    frames.append(pd.DataFrame({
        "FPR": [0, 1], "TPR": [0, 1], "Order": [0, 1], "Curve": reference, "Style": "Reference",
    }))
    palette = dict(zip(MODEL_RESULT_KEYS, ["#993D80", "#6040A3", "#A35318", "#20716A", "#235899", "#BC3544", "#565D1C", "#C34091"]))
    st.vega_lite_chart(pd.concat(frames, ignore_index=True), {
        "height": 390,
        "mark": {"type": "line", "strokeWidth": 2.5, "clip": True},
        "encoding": {
            "x": {"field": "FPR", "type": "quantitative", "title": "False positive rate (Gamma → Hadron)",
                  "scale": {"domain": [0, 1]}},
            "y": {"field": "TPR", "type": "quantitative", "title": "True positive rate (Hadron recall)",
                  "scale": {"domain": [0, 1]}},
            "order": {"field": "Order", "type": "quantitative"},
            "color": {
                "field": "Curve", "type": "nominal", "title": None,
                "scale": {"domain": [*labels, reference],
                          "range": [*(palette[name] for name in curves), "#76697A"]},
                "legend": {"orient": "bottom", "columns": 1, "labelLimit": 320},
            },
            "strokeDash": {
                "field": "Style", "type": "nominal", "legend": None,
                "scale": {"domain": ["Model", "Reference"], "range": [[1, 0], [6, 4]]},
            },
        },
    }, width="stretch")


def show_roc_evaluation(dataset: DatasetSplit, results: dict) -> None:
    """Reuse fitted models or fit the recorded configurations on training rows only."""
    st.subheader("Held-out ROC curves and AUC")
    st.caption(
        f"{len(dataset.test[1]):,} test records · Positive class Hadron (1) · Negative class Gamma (0). "
        "If a fitted model is unavailable, its recorded parameters are fitted on the training partition."
    )
    models = {name: results[name].model if name in results else None for name in MODEL_RESULT_KEYS}
    cached = st.session_state.get("roc_model_reports", {})
    reports = {
        name: entry for name, entry in cached.items()
        if entry[0] is models[name]
    }
    pending = [name for name in models if name not in reports]
    if st.button("Evaluate ROC and AUC", disabled=not pending):
        try:
            with st.spinner("Evaluating ROC curves on the shared held-out split…"):
                for name in pending:
                    fitted = models[name]
                    columns = list(recorded_feature_columns(name))
                    estimator = fitted
                    if estimator is None:
                        x_train, y_train = dataset.training
                        estimator = recorded_model(name).fit(x_train[columns], y_train)
                    x_test, y_test = dataset.test
                    reports[name] = (fitted, roc_metrics(estimator, x_test[columns], y_test))
        except ValueError as error:
            st.error(f"ROC evaluation could not finish. {error}")
    st.session_state["roc_model_reports"] = reports
    curves = {name: reports[name][1] for name in models if name in reports}
    if curves:
        st.table(pd.DataFrame({"ROC AUC": {name: f"{curve['auc']:.6f}" for name, curve in curves.items()}}))
        st.markdown("**Combined ROC curves**")
        show_roc_chart(curves)
        for name, curve in curves.items():
            with st.expander(f"{name} ROC curve"):
                show_roc_chart({name: curve})


def render() -> None:
    """Compare classification and ROC results using the shared dataset snapshot."""
    st.title(MODEL_COMPARISON.title)
    st.write(MODEL_COMPARISON.description)
    dataset = get_session_dataset()
    if dataset is None:
        return
    results = get_model_results()
    show_existing_results(results)
    show_roc_evaluation(dataset, results)


render()
