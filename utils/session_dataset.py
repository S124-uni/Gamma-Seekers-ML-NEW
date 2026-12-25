"""Share one versioned MAGIC data split across Streamlit model pages."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import pandas as pd
import streamlit as st

from models.fold_local_nb import FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED
from models.naive_bayes import (
    GAUSSIAN_NB_ALL_BASELINE_NAME,
    GAUSSIAN_NB_ALL_NAME,
    GAUSSIAN_NB_SELECTED_BASELINE_NAME,
    GAUSSIAN_NB_SELECTED_NAME,
)
from utils.preprocessing import DATA_PATH, clean_dataset, separate_features_target, split_dataset


Partition = tuple[pd.DataFrame, pd.Series]
DATASET_KEY = "magic_dataset_split"
MODEL_RESULT_KEYS = {
    "Baseline Decision Tree": "decision_tree_result",
    "Tuned Decision Tree": "tuned_decision_tree_result",
    "Baseline Random Forest": "random_forest_result",
    "Tuned Random Forest": "tuned_random_forest_result",
    "Baseline SVM": "baseline_svm_result",
    "Tuned SVM": "svm_result",
    "Baseline XGBoost": "baseline_xgboost_result",
    "Tuned XGBoost": "xgboost_result",
    GAUSSIAN_NB_ALL_NAME: "gaussian_nb_all_result",
    GAUSSIAN_NB_SELECTED_NAME: "gaussian_nb_selected_result",
    GAUSSIAN_NB_ALL_BASELINE_NAME: "gaussian_nb_all_baseline_result",
    GAUSSIAN_NB_SELECTED_BASELINE_NAME: "gaussian_nb_selected_baseline_result",
}
EXPERIMENT_KEYS = MODEL_RESULT_KEYS | {
    FOLD_LOCAL_BASELINE: "gaussian_nb_fold_local_baseline",
    FOLD_LOCAL_TUNED: "gaussian_nb_fold_local_tuned",
}
# Register any future model or report state here if it depends on the dataset.
DATASET_DEPENDENT_KEYS = (
    *EXPERIMENT_KEYS.values(),
    "decision_tree_example",
    "public_prediction_scope",
    "public_example_index",
    "public_example_class",
    "public_prediction_result",
    "prediction_test_scope",
    "prediction_test_result",
    "prediction_test_sample",
    "prediction_model_reports",
    "roc_model_reports",
    "feature_importance_reports",
    "verified_registry",
    "reviewed_saved_model",
    "experiment_test_reports",
    "review_activation",
    "activation_pending",
)


@dataclass(frozen=True)
class DatasetSplit:
    """The original row indices and labels for one CSV version in this session."""

    fingerprint: str
    training: Partition
    test: Partition


def get_session_dataset() -> DatasetSplit | None:
    """Verify the CSV and prepare the shared split once per observed version."""
    try:
        csv_bytes = DATA_PATH.read_bytes()
    except OSError as error:
        st.error(f"Could not read the dataset. {error}")
        return None

    fingerprint = sha256(csv_bytes).hexdigest()
    snapshot = st.session_state.get(DATASET_KEY)
    if snapshot is not None:
        if snapshot.fingerprint == fingerprint:
            return snapshot
        # Invalidate before parsing so even malformed replacements clear stale results.
        st.session_state.pop(DATASET_KEY)
        for key in DATASET_DEPENDENT_KEYS:
            st.session_state.pop(key, None)
        st.warning("The dataset changed. Previous models and test results were cleared.")

    try:
        raw = pd.read_csv(BytesIO(csv_bytes))
        features, target = separate_features_target(clean_dataset(raw))
        x_train, x_test, y_train, y_test = split_dataset(features, target)
    except ValueError as error:
        st.error(f"Could not prepare the dataset. {error}")
        return None

    snapshot = DatasetSplit(fingerprint, (x_train, y_train), (x_test, y_test))
    st.session_state[DATASET_KEY] = snapshot
    return snapshot
