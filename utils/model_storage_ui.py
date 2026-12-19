"""Streamlit controls for model artifacts."""

import streamlit as st

from models.naive_bayes import (
    GAUSSIAN_NB_ALL_NAME,
    GAUSSIAN_NB_SELECTED_NAME,
    GAUSSIAN_NB_SELECTED_BASELINE_NAME,
)
from models.recorded_models import recorded_feature_columns
from utils.model_evaluation import restore_held_out_metrics
from utils.model_storage import artifact_paths, load_model, recorded_evaluation, save_model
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
            diagnostic_paths = None
            verified_sizes = {}
            try:
                if name == GAUSSIAN_NB_SELECTED_BASELINE_NAME:
                    model_file, metadata_file = artifact_paths(name)
                    diagnostic_paths = (
                        model_file.resolve(),
                        metadata_file.resolve(),
                    )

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

                if diagnostic_paths is not None:
                    model_path, metadata_path = diagnostic_paths

                    if path.resolve() != model_path:
                        raise ValueError(
                            f"save_model returned {path.resolve()}, expected {model_path}."
                        )

                    for label, file_path in (
                        ("model", model_path),
                        ("metadata", metadata_path),
                    ):
                        if not file_path.is_file():
                            raise OSError(f"{label} file is missing: {file_path}")

                        size = file_path.stat().st_size
                        if size == 0:
                            raise OSError(f"{label} file is empty: {file_path}")
                        verified_sizes[label] = size

                    try:
                        load_model(name, dataset.fingerprint)
                    except Exception as error:
                        raise ValueError(
                            f"Post-save load verification failed "
                            f"({type(error).__name__}): {error}"
                        ) from error
            except (OSError, ValueError, EOFError) as error:
                if diagnostic_paths is not None:
                    st.error(
                        f"Save or verification failed for {name}. {error} "
                        f"Model: {diagnostic_paths[0]}; "
                        f"metadata: {diagnostic_paths[1]}"
                    )
                else:
                    st.error(f"Could not save {name}. {error}")
            else:
                if diagnostic_paths is not None:
                    st.success(f"Saved and verified {path.name}.")
                    st.caption(
                        f"Model: {diagnostic_paths[0]} "
                        f"({verified_sizes['model']} bytes) · "
                        f"Metadata: {diagnostic_paths[1]} "
                        f"({verified_sizes['metadata']} bytes)"
                    )
                else:
                    st.success(f"Saved {path.name}.")
