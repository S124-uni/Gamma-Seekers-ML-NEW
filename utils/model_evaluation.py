"""Classification metrics shared by validation and held-out evaluations."""

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve

from utils.preprocessing import TARGET_ENCODING


CLASS_NAMES = {TARGET_ENCODING["g"]: "Gamma", TARGET_ENCODING["h"]: "Hadron"}
CLASS_LABELS = list(CLASS_NAMES)
REPORT_NAMES = [f"{CLASS_NAMES[label]} ({label})" for label in CLASS_LABELS]


def roc_metrics(model, features: pd.DataFrame, actual: pd.Series) -> dict:
    """Return the held-out ROC and AUC using Hadron (1) scores."""
    positive = TARGET_ENCODING["h"]
    positive_column = list(model.classes_).index(positive)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(features)[:, positive_column]
    else:
        # Binary SVC margins point toward classes_[1].
        scores = model.decision_function(features)
        if positive_column == 0:
            scores = -scores
    is_hadron = actual.eq(positive)
    false_positive_rate, true_positive_rate, _ = roc_curve(is_hadron, scores, pos_label=True)
    return {
        "fpr": false_positive_rate,
        "tpr": true_positive_rate,
        "auc": float(roc_auc_score(is_hadron, scores)),
    }


def classification_metrics(actual: pd.Series, predicted) -> dict:
    """Calculate metrics with Gamma (0) first and Hadron (1) second."""
    correct = int(accuracy_score(actual, predicted, normalize=False))
    return {
        "accuracy": accuracy_score(actual, predicted),
        "correct": correct,
        "incorrect": len(actual) - correct,
        "matrix": confusion_matrix(actual, predicted, labels=CLASS_LABELS),
        "report": classification_report(
            actual, predicted, labels=CLASS_LABELS, target_names=REPORT_NAMES,
            output_dict=True, zero_division=0,
        ),
    }


def report_table(metrics: dict) -> pd.DataFrame:
    """Format the per-class and average rows of a classification report."""
    report = metrics["report"]
    rows = [*REPORT_NAMES, "macro avg", "weighted avg"]
    return pd.DataFrame.from_dict({name: report[name] for name in rows}, orient="index").rename(
        columns={"precision": "Precision", "recall": "Recall", "f1-score": "F1-score", "support": "Support"}
    ).round(4)


def confusion_table(metrics: dict) -> pd.DataFrame:
    """Label actual rows and predicted columns for display."""
    return pd.DataFrame(
        metrics["matrix"],
        index=[f"Actual {name}" for name in REPORT_NAMES],
        columns=[f"Predicted {name}" for name in REPORT_NAMES],
    )
