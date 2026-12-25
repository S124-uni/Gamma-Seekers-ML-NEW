"""Classification metrics shared by validation and held-out evaluations."""

from math import isclose

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, auc, classification_report, confusion_matrix, roc_auc_score, roc_curve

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


def probability_table(model, event: pd.DataFrame) -> pd.DataFrame | None:
    """Format class probability estimates when the fitted estimator exposes them."""
    if not hasattr(model, "predict_proba"):
        return None
    return pd.DataFrame(
        {"Estimated probability": [f"{score:.2%}" for score in model.predict_proba(event)[0]]},
        index=pd.Index([CLASS_NAMES[label] for label in model.classes_], name="Class"),
    )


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


def restore_held_out_metrics(model, features: pd.DataFrame, actual: pd.Series, saved: dict) -> tuple[dict, dict]:
    """Reuse valid artifact diagnostics and calculate only the missing or invalid parts."""
    classification = saved.get("held_out")
    if not _valid_classification(classification, actual):
        classification = classification_metrics(actual, model.predict(features))

    roc = saved.get("roc")
    if not _valid_roc(roc):
        roc = roc_metrics(model, features, actual)
    return classification, roc


def _valid_classification(metrics: dict | None, actual: pd.Series) -> bool:
    """Check report structure and consistency with the held-out class counts."""
    try:
        matrix = np.asarray(metrics["matrix"], dtype=float)
        counts = [int(actual.eq(label).sum()) for label in CLASS_LABELS]
        if (
            matrix.shape != (2, 2)
            or not np.isfinite(matrix).all()
            or (matrix < 0).any()
            or not np.equal(matrix, np.floor(matrix)).all()
            or matrix.sum(axis=1).tolist() != counts
        ):
            return False
        correct = int(matrix.trace())
        if (
            metrics["correct"] != correct
            or metrics["incorrect"] != len(actual) - correct
            or not isclose(metrics["accuracy"], correct / len(actual), abs_tol=1e-12)
        ):
            return False

        report = metrics["report"]
        for name, support in zip([*REPORT_NAMES, "macro avg", "weighted avg"], [*counts, len(actual), len(actual)]):
            row = report[name]
            if row["support"] != support or not all(
                0 <= row[metric] <= 1 for metric in ("precision", "recall", "f1-score")
            ):
                return False
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return False
    return True


def _valid_roc(metrics: dict | None) -> bool:
    """Check ROC endpoint, ordering, and AUC consistency."""
    try:
        fpr, tpr = (np.asarray(metrics[key], dtype=float) for key in ("fpr", "tpr"))
        monotonic = all(
            values.ndim == 1 and values.size >= 2 and values[0] == 0 and values[-1] == 1
            and (np.diff(values) >= 0).all()
            for values in (fpr, tpr)
        )
        return monotonic and isclose(metrics["auc"], auc(fpr, tpr), abs_tol=1e-12)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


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
