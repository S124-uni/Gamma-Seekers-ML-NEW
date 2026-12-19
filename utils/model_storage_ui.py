"""Streamlit controls for model artifacts."""

import streamlit as st

from models.naive_bayes import GAUSSIAN_NB_ALL_NAME, GAUSSIAN_NB_SELECTED_NAME
from models.recorded_models import recorded_feature_columns
from utils.model_evaluation import restore_held_out_metrics
from utils.model_storage import load_model, recorded_evaluation, save_model
from utils.session_dataset import MODEL_RESULT_KEYS, DatasetSplit, get_model_results


def show_model_storage(dataset: DatasetSplit) -> None:
    """Save the selected configuration or load its authenticated local artifact."""
    with st.expander("Saved Models"):
        tuned_naive_bayes = {GAUSSIAN_NB_ALL_NAME, GAUSSIAN_NB_SELECTED_NAME}
        name = st.selectbox(
            "Saved model configuration",
            list(MODEL_RESULT_KEYS),
            format_func=lambda option: f"{option} — Tuned" if option in tuned_naive_bayes else option,
        )
        st.caption("Load uses a verified local or bundled model. Save copies the active model to this workspace.")
        load, save = st.columns(2)
        if load.button("Load Saved Model"):
            try:
                result = load_model(name, dataset.fingerprint)
                features, target = dataset.test
                held_out, roc = restore_held_out_metrics(
                    result.model, features.loc[:, list(recorded_feature_columns(name))], target,
                    result.evaluation,
                )
            except (OSError, ValueError, EOFError) as error:
                st.error(f"Could not load {name}. {error}")
            else:
                st.session_state.setdefault("loaded_model_results", {})[name] = result
                st.session_state.setdefault("prediction_model_reports", {})[name] = (result.model, held_out)
                st.session_state.setdefault("roc_model_reports", {})[name] = (result.model, roc)
                st.success(f"{name} loaded. It is available on the prediction and diagnostics pages.")
        active = st.session_state.get("loaded_model_results", {}).get(name)
        if active is not None:
            scores = active.evaluation
            if "accuracy_mean" in scores and "macro_f1_mean" in scores:
                st.caption(f"Mean CV accuracy {scores['accuracy_mean']:.2%} | "
                           f"Mean CV macro F1 {scores['macro_f1_mean']:.4f}")
            if "folds" in scores and name.endswith(("SVM", "XGBoost")):
                st.caption("Five training folds in order. Hadron is the positive class.")
                st.table(scores["folds"])
        if save.button("Save Model"):
            try:
                result = get_model_results().get(name)
                if result is None:
                    result = load_model(name, dataset.fingerprint)
                model = result.model
                evaluation = recorded_evaluation(result)
                for field, key in (("held_out", "prediction_model_reports"), ("roc", "roc_model_reports")):
                    cached = st.session_state.get(key, {}).get(name)
                    if cached is not None and cached[0] is model:
                        evaluation[field] = cached[1]
                path = save_model(name, model, dataset.fingerprint, evaluation)
            except (OSError, ValueError, EOFError) as error:
                st.error(f"Could not save {name}. {error}")
            else:
                st.success(f"Saved {path.name}.")
