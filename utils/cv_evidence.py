"""Normalize existing CV evidence while keeping missing fold data explicit."""

from math import isclose

from utils.cv_protocol import fold_statistics, search_statistics
from utils.preprocessing import make_cv


def _recalls(accuracy, f1, metric, gamma, hadron):
    """Recover the unique compatible class counts from saved fold scores."""
    correct = round(accuracy * (gamma + hadron))
    errors = gamma + hadron - correct
    if errors == 0:
        return 1.0, 1.0
    matches = []
    for g_correct in range(max(0, correct - hadron), min(correct, gamma) + 1):
        h_correct = correct - g_correct
        h_f1 = 2 * h_correct / (2 * h_correct + errors)
        expected = h_f1 if metric == "f1" else (h_f1 + 2 * g_correct / (2 * g_correct + errors)) / 2
        if isclose(f1, expected, rel_tol=0, abs_tol=1e-12):
            matches.append((g_correct / gamma, h_correct / hadron))
    return matches[0] if len(matches) == 1 else None


def cv_evidence(evaluation, target):
    """Return per-metric evidence from an artifact or current training report."""
    if "cv_metrics" in evaluation:
        return evaluation["cv_metrics"]

    result = {}
    for metric, field in (("accuracy", "accuracy"), ("f1_macro", "macro_f1")):
        if f"{field}_mean" in evaluation and f"{field}_std" in evaluation:
            result[metric] = {"mean": evaluation[f"{field}_mean"], "std": evaluation[f"{field}_std"]}

    search = evaluation.get("original_search")
    rows = evaluation.get("folds", [])
    if search:
        scores, index = search["cv_results"], search["best_index"]
        result.update(search_statistics(scores, index))
        if not rows and scores.get("split0_test_accuracy") is not None:
            rows = [
                {"accuracy": scores[f"split{fold}_test_accuracy"][index],
                 "f1_macro": scores[f"split{fold}_test_f1_macro"][index]}
                for fold in range(5)
            ]

    if len(rows) != 5 or "gamma_recall" in result:
        return result
    supports = [
        (int(target.iloc[validation].eq(0).sum()), int(target.iloc[validation].eq(1).sum()))
        for _, validation in make_cv().split(target, target)
    ]
    recalls = []
    for row, (gamma, hadron) in zip(rows, supports):
        if "gamma" in row and "hadron" in row:
            recalls.append(tuple(
                row[label]["tp"] / (row[label]["tp"] + row[label]["fn"])
                for label in ("gamma", "hadron")
            ))
        elif "accuracy" in row:
            score_key = next((key for key in ("hadron_f1", "f1", "f1_macro", "macro_f1") if key in row), None)
            if score_key:
                source = "f1" if score_key in ("f1", "hadron_f1") else "f1_macro"
                pair = _recalls(row["accuracy"], row[score_key], source, gamma, hadron)
                if pair is not None:
                    recalls.append(pair)
    if len(recalls) == 5:
        for key, column in (("gamma_recall", 0), ("hadron_recall", 1)):
            result[key] = fold_statistics(pair[column] for pair in recalls)
    return result
