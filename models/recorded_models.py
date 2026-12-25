"""Reconstruct the recorded model configurations for diagnostics and storage."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from models.fold_local_nb import FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED, fold_local_model
from models.svm import build_svm
from models.xgboost_model import build_xgboost
from models.naive_bayes import (
    ALL_FEATURES,
    GAUSSIAN_NB_ALL_BASELINE_NAME,
    GAUSSIAN_NB_ALL_NAME,
    GAUSSIAN_NB_SELECTED_BASELINE_NAME,
    GAUSSIAN_NB_SELECTED_NAME,
    NOTEBOOK_SELECTED_FEATURES,
)
from utils.preprocessing import RANDOM_STATE


def recorded_model(name: str):
    """Create an unfitted estimator using the original baseline or search winner."""
    return {
        FOLD_LOCAL_BASELINE: fold_local_model,
        FOLD_LOCAL_TUNED: lambda: fold_local_model().set_params(nb__var_smoothing=1e-12),
        "Baseline SVM": build_svm,
        "Baseline XGBoost": lambda: build_xgboost().set_params(max_depth=6, n_estimators=100),
        "Tuned SVM": lambda: build_svm().set_params(svc__C=10),
        "Tuned XGBoost": lambda: build_xgboost().set_params(max_depth=3, n_estimators=200),
        "Baseline Decision Tree": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Tuned Decision Tree": lambda: DecisionTreeClassifier(
            random_state=RANDOM_STATE, criterion="gini", max_depth=10,
            min_samples_split=20, min_samples_leaf=2,
        ),
        "Baseline Random Forest": lambda: RandomForestClassifier(random_state=RANDOM_STATE),
        "Tuned Random Forest": lambda: RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=1, n_estimators=200, max_depth=None,
            min_samples_split=5, min_samples_leaf=1, max_features="sqrt",
        ),
        GAUSSIAN_NB_ALL_NAME: lambda: GaussianNB(var_smoothing=10 ** -7.5),
        GAUSSIAN_NB_SELECTED_NAME: lambda: GaussianNB(var_smoothing=1e-6),
        GAUSSIAN_NB_ALL_BASELINE_NAME: GaussianNB,
        GAUSSIAN_NB_SELECTED_BASELINE_NAME: GaussianNB,
    }[name]()


def recorded_feature_columns(name: str) -> tuple[str, ...]:
    """Return the fixed feature order associated with a recorded model identity."""
    if name == GAUSSIAN_NB_ALL_NAME:
        return ALL_FEATURES
    if name == GAUSSIAN_NB_ALL_BASELINE_NAME:
        return ALL_FEATURES
    if name == GAUSSIAN_NB_SELECTED_NAME:
        return NOTEBOOK_SELECTED_FEATURES
    if name == GAUSSIAN_NB_SELECTED_BASELINE_NAME:
        return NOTEBOOK_SELECTED_FEATURES
    if name in {
        FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED,
        "Baseline SVM", "Tuned SVM", "Baseline XGBoost", "Tuned XGBoost",
        "Baseline Decision Tree", "Tuned Decision Tree",
        "Baseline Random Forest", "Tuned Random Forest",
    }:
        return ALL_FEATURES
    raise ValueError("Unsupported recorded model.")
