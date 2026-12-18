"""Reconstruct the recorded configurations for model diagnostics."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from models.svm import build_svm
from models.xgboost_model import build_xgboost
from utils.preprocessing import RANDOM_STATE


def recorded_model(name: str):
    """Create an unfitted estimator using the original baseline or search winner."""
    return {
        "SVM": lambda: build_svm().set_params(svc__C=10),
        "XGBoost": lambda: build_xgboost().set_params(max_depth=3, n_estimators=200),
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
    }[name]()
