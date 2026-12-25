"""Comparable permutation diagnostics for verified, already fitted models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


REPEATS = 30
SEED = 42
SCORING = "f1_macro"
MEAN = "Mean macro F1 decrease"
DEVIATION = "Standard deviation"
EVIDENCE_PATH = Path(__file__).resolve().parents[1] / "docs" / "permutation-importance.json"


def load_recorded_permutation(record, dataset) -> pd.DataFrame | None:
    """Use the reviewed diagnostic only for the exact dataset, artifact, and protocol."""
    if not EVIDENCE_PATH.is_file():
        return None
    try:
        evidence = json.loads(EVIDENCE_PATH.read_bytes())
        if (
            evidence["dataset_fingerprint"] != dataset.fingerprint
            or evidence["test_records"] != len(dataset.test[1])
            or evidence["protocol"] != {"repeats": REPEATS, "seed": SEED, "scoring": SCORING}
        ):
            return None
        entry = evidence["configurations"][record.name]
        identity = record.reference()
        if any(entry[field] != identity[field] for field in ("artifact_sha256", "metadata_sha256")):
            return None
        table = pd.DataFrame(entry["feature_metrics"])[["Rank", "Feature", MEAN, DEVIATION]]
        selected = record.metadata.get("selected_features", record.metadata["feature_order"])
        if (
            len(table) != len(selected)
            or set(table["Feature"]) != set(selected)
            or table["Rank"].tolist() != list(range(1, len(table) + 1))
            or not table[MEAN].is_monotonic_decreasing
            or not np.isfinite(table[[MEAN, DEVIATION]].to_numpy(dtype=float)).all()
            or (table[DEVIATION] < 0).any()
        ):
            return None
        return table
    except (KeyError, AttributeError, TypeError, ValueError, OSError):
        return None


def permutation_table(record, test) -> pd.DataFrame:
    """Shuffle inputs to the complete estimator on the common historical test rows."""
    features, target = test
    order = tuple(record.metadata["feature_order"])
    if (
        order != tuple(record.model.feature_names_in_)
        or len(set(order)) != len(order)
        or not set(order).issubset(features.columns)
        or not features.index.equals(target.index)
    ):
        raise ValueError("Test rows or feature order do not match the verified artifact.")

    selected = tuple(record.metadata.get("selected_features", order))
    if selected != order:
        selector = getattr(record.model, "named_steps", {}).get("selection")
        canonical = tuple(feature for feature in order if feature in selected)
        if selector is None or tuple(selector.selected_features_) != selected or canonical != selected:
            raise ValueError("The fitted pipeline's selected features do not match its metadata.")

    scores = permutation_importance(
        record.model, features.loc[:, list(order)], target,
        scoring=SCORING, n_repeats=REPEATS, random_state=SEED, n_jobs=1,
    )
    if not np.isfinite(scores.importances).all():
        raise ValueError("Permutation scores must be finite.")
    table = pd.DataFrame({
        "Feature": order, MEAN: scores.importances_mean, DEVIATION: scores.importances_std,
    })
    if selected != order:
        unused = table.loc[~table["Feature"].isin(selected), MEAN]
        if not np.allclose(unused, 0, atol=1e-12, rtol=0):
            raise ValueError("An excluded feature affected the fitted pipeline's predictions.")
        table = table.loc[table["Feature"].isin(selected)]
    table = table.sort_values(MEAN, ascending=False, kind="stable").reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))
    return table
