"""Read-only access to protected operational and scientific diagnostics."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import pandas as pd

from utils.access import require_admin
from utils.model_registry import REVIEWED_MODEL_NAMES, approved_model
from utils.model_storage import SUBMISSION_DIRECTORY, artifact_paths, load_model
from utils.preprocessing import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN, TARGET_ENCODING, clean_dataset, validate_dataset


@dataclass(frozen=True)
class DatasetHealth:
    fingerprint: str
    raw_records: int
    cleaned_records: int
    features: int
    missing_values: int
    duplicate_records: int
    invalid_numeric_values: int
    invalid_labels: int
    class_counts: dict
    schema_valid: bool


def dataset_health():
    """Read only the canonical CSV and return aggregates, never source rows."""
    require_admin()
    content = DATA_PATH.read_bytes()
    raw = pd.read_csv(BytesIO(content))
    cleaned = clean_dataset(raw)
    features = cleaned.reindex(columns=[name for name in FEATURE_COLUMNS if name in cleaned])
    numeric = features.apply(pd.to_numeric, errors="coerce")
    invalid = (features.notna() & numeric.isna()) | numeric.isin([float("-inf"), float("inf")])
    labels = cleaned[TARGET_COLUMN] if TARGET_COLUMN in cleaned else pd.Series(dtype="object")
    try:
        validate_dataset(cleaned)
    except ValueError:
        schema_valid = False
    else:
        schema_valid = True
    return DatasetHealth(
        sha256(content).hexdigest(), len(raw), len(cleaned),
        len(cleaned.columns) - (TARGET_COLUMN in cleaned),
        int(cleaned.isna().sum().sum()), len(raw) - len(cleaned), int(invalid.sum().sum()),
        int((labels.notna() & ~labels.isin(TARGET_ENCODING)).sum()),
        {code: int(labels.eq(code).sum()) for code in TARGET_ENCODING}, schema_valid,
    )


def model_inventory():
    """Report presence of catalog files without opening or deserializing them."""
    require_admin()
    regular_directory = SUBMISSION_DIRECTORY.is_dir() and not SUBMISSION_DIRECTORY.is_symlink()
    return {
        name: regular_directory and all(
            (file := SUBMISSION_DIRECTORY / path.name).is_file() and not file.is_symlink()
            for path in artifact_paths(name)
        )
        for name in REVIEWED_MODEL_NAMES
    }


def verified_model_metadata(name, fingerprint):
    """Return safe metadata only after the existing authenticated loader verifies it."""
    require_admin()
    verified = load_model(name, fingerprint, bundled=True).metadata
    return {key: verified[key] for key in (
        "model_name", "artifact_sha256", "feature_order", "hyperparameters", "versions", "format_version",
    )}


def approved_history(dataset):
    """Expose historical metrics only when they come from authenticated stored evidence."""
    require_admin()
    record = approved_model(dataset)
    if record is None:
        return None, None, None
    evidence = record.result.evaluation
    historical = evidence.get("held_out")
    curve = evidence.get("roc")
    # Use only the recorded aggregates on this read-only dashboard.
    return (
        record,
        historical if historical is record.test else None,
        curve if curve is record.roc else None,
    )
