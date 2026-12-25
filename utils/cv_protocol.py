"""Shared five-fold classification scores for the MAGIC training partition."""

from statistics import mean, pstdev

from sklearn.metrics import make_scorer, recall_score

CV_SCORING = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "f1": "f1",  # Keep Hadron F1 available for continuity with the original searches.
    "gamma_recall": make_scorer(recall_score, pos_label=0, zero_division=0),
    "hadron_recall": make_scorer(recall_score, pos_label=1, zero_division=0),
}

REPORTED_SCORES = ("accuracy", "f1_macro", "gamma_recall", "hadron_recall")


def fold_statistics(folds):
    """Calculate unweighted mean and population SD from five validation scores."""
    values = [float(value) for value in folds]
    if len(values) != 5:
        raise ValueError("Exactly five validation scores are required.")
    return {"folds": values, "mean": mean(values), "std": pstdev(values)}


def search_statistics(cv_results, index):
    """Extract validation-fold diagnostics for one GridSearchCV candidate."""
    return {
        metric: fold_statistics(cv_results[f"split{fold}_test_{metric}"][index] for fold in range(5))
        for metric in REPORTED_SCORES
        if f"split0_test_{metric}" in cv_results
    }
