"""Shared dataset preparation for all Gamma Seekers models.

Use the training partition for cross-validation and hyperparameter tuning.
Place any learned preprocessing inside the model's scikit-learn pipeline so it
is fitted independently in each training fold. Reserve the test partition for
final evaluation.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "telescope_data.csv"
FEATURE_COLUMNS = (
    "fLength", "fWidth", "fSize", "fConc", "fConc1",
    "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist",
)
TARGET_COLUMN = "class"
TARGET_ENCODING = {"g": 0, "h": 1}
RANDOM_STATE = 42
TEST_SIZE = 0.30


def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the original CSV. The default path is independent of the working directory."""
    return pd.read_csv(path)


def clean_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop the exported index and exact duplicate records, retaining source row indices."""
    # Drop the exported index first so it cannot make duplicate events look unique.
    return raw.drop(columns="Unnamed: 0", errors="ignore").drop_duplicates()


def validate_dataset(data: pd.DataFrame) -> None:
    """Raise ValueError for an invalid schema, missing data, or invalid feature/label values."""
    expected = {*FEATURE_COLUMNS, TARGET_COLUMN}
    if not data.columns.is_unique or set(data.columns) != expected:
        missing = sorted(expected - set(data.columns))
        unexpected = sorted(set(data.columns) - expected)
        raise ValueError(
            "Expected the ten original feature columns and one class column. "
            f"Missing: {missing}; unexpected: {unexpected}; "
            f"duplicate column names: {not data.columns.is_unique}."
        )

    missing_counts = data.isna().sum()
    if missing_counts.any():
        raise ValueError(f"Missing values by column: {missing_counts[missing_counts > 0].to_dict()}")

    features = data.loc[:, list(FEATURE_COLUMNS)]
    if features.select_dtypes(include="number").shape[1] != len(FEATURE_COLUMNS):
        raise ValueError("All ten feature columns must be numeric.")
    if features.isin([float("inf"), float("-inf")]).any().any():
        raise ValueError("Feature values must be finite.")
    if set(data[TARGET_COLUMN]) != set(TARGET_ENCODING):
        raise ValueError("The class column must contain both labels 'g' and 'h' and no other labels.")


def separate_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate the cleaned data, then return all ten features and the encoded target."""
    validate_dataset(data)
    features = data.loc[:, list(FEATURE_COLUMNS)]
    target = data[TARGET_COLUMN].map(TARGET_ENCODING).astype("int64")
    return features, target


def split_dataset(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return X_train, X_test, y_train, and y_test using the shared stratified 70/30 split."""
    return train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=target
    )


def make_cv() -> StratifiedKFold:
    """Return a fresh, deterministic five-fold stratified splitter for training data."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def main() -> None:
    """Run the preparation workflow and print observed counts and class proportions."""
    raw = load_dataset()
    cleaned = clean_dataset(raw)
    features, target = separate_features_target(cleaned)
    x_train, x_test, y_train, y_test = split_dataset(features, target)

    print(f"Original records: {len(raw):,}")
    print(f"Cleaned records: {len(cleaned):,}")
    print(f"Removed duplicates: {len(raw) - len(cleaned):,}")
    print(f"Features: {features.shape[1]}")
    for name, labels in (("Cleaned", target), ("Training", y_train), ("Testing", y_test)):
        gamma = int(labels.eq(TARGET_ENCODING["g"]).sum())
        hadron = int(labels.eq(TARGET_ENCODING["h"]).sum())
        print(
            f"{name} distribution ({len(labels):,} records): "
            f"Gamma {gamma:,} ({gamma / len(labels):.2%}), "
            f"Hadron {hadron:,} ({hadron / len(labels):.2%})"
        )
    print(f"Training/test row overlap: {len(x_train.index.intersection(x_test.index))}")


if __name__ == "__main__":
    main()
