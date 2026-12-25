"""Identify verified model versions and keep public approval separate from experiments."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st

from models.fold_local_nb import FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED
from models.naive_bayes import GAUSSIAN_NB_SELECTED_BASELINE_NAME, GAUSSIAN_NB_SELECTED_NAME
from utils.access import is_admin
from utils.cv_evidence import cv_evidence
from utils.model_evaluation import restore_held_out_metrics
from utils.model_storage import MODEL_DIRECTORY, SavedModelResult, artifact_paths, load_model
from utils.session_dataset import EXPERIMENT_KEYS, MODEL_RESULT_KEYS
from utils.submission_artifacts import RELEASE_APPROVAL

APPROVAL_PATH = MODEL_DIRECTORY / ".approved_model.json"
EVIDENCE_PATH = Path(__file__).resolve().parents[1] / "docs" / "final-cv-evidence.json"
FOLD_LOCAL_BUNDLES = (FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED)
REVIEWED_MODEL_NAMES = (*MODEL_RESULT_KEYS, *FOLD_LOCAL_BUNDLES)
HISTORICAL_SUBSETS = {GAUSSIAN_NB_SELECTED_BASELINE_NAME, GAUSSIAN_NB_SELECTED_NAME}
ALGORITHMS = ("Decision Tree", "Random Forest", "SVM", "XGBoost", "Gaussian Naive Bayes")


@dataclass(frozen=True)
class ModelRecord:
    name: str
    algorithm: str
    configuration: str
    feature_set: str
    version: str
    result: SavedModelResult
    cv: dict
    cv_source: str
    test: dict
    roc: dict
    test_source: str
    eligible: bool

    @property
    def metadata(self):
        return self.result.metadata

    @property
    def model(self):
        return self.result.model

    def reference(self):
        return {
            "name": self.name,
            "version": self.version,
            "metadata_sha256": self.result.metadata_digest,
            "artifact_sha256": self.metadata["artifact_sha256"],
            "dataset_fingerprint": self.metadata["dataset_fingerprint"],
        }


def resolve_bundle(name, dataset):
    """Resolve one authenticated bundled model and diagnostics for one dataset."""
    if name not in REVIEWED_MODEL_NAMES:
        raise ValueError("Unknown bundled configuration.")
    fingerprint = dataset.fingerprint
    cache = st.session_state.get("verified_registry")
    if cache is None or cache[0] != fingerprint:
        cache = (fingerprint, {})
        st.session_state["verified_registry"] = cache
    records = cache[1]
    if name in records:
        return records[name]

    result = load_model(name, fingerprint, bundled=True)
    metadata = result.metadata
    evaluation = result.evaluation
    fold_local = name in FOLD_LOCAL_BUNDLES
    algorithm = "Gaussian Naive Bayes" if fold_local else next(item for item in ALGORITHMS if item in name)
    configuration = "Baseline" if "Baseline" in name else "Tuned"
    feature_set = "Fold-local 7" if fold_local else "Historical selected 7" if name in HISTORICAL_SUBSETS else "All 10"
    cv = cv_evidence(evaluation, dataset.training[1])
    if fold_local:
        cv_source = evaluation.get("cv_source", "Nested training CV benchmark")
    elif name in HISTORICAL_SUBSETS:
        cv_source = "Historical fixed subset, selected before validation folds"
    elif evaluation.get("original_search"):
        cv_source = f"Original search, refit {evaluation['original_search']['refit_metric']}"
    elif evaluation.get("cv_source"):
        cv_source = "Original candidate fold scores"
    else:
        cv_source = "Original baseline folds"
    if "fixed_configuration_cv_and_refit_seconds" in evaluation:
        cv_source = "Reconstructed fixed-configuration CV, aggregate evidence only"
        if EVIDENCE_PATH.is_file():
            evidence = json.loads(EVIDENCE_PATH.read_bytes())
            record = evidence["fixed_tree_cv"].get(name)
            if (
                record and evidence["dataset_fingerprint"] == fingerprint
                and record["artifact_sha256"] == metadata["artifact_sha256"]
            ):
                cv = record["cv_metrics"]
                cv_source = record["provenance"]
    if name.endswith(("SVM", "XGBoost", "Naive Bayes (All 10 Features)")):
        cv_source += "; class recalls recovered from saved fold counts or scores"
    features, target = dataset.test
    test, roc = restore_held_out_metrics(
        result.model, features.loc[:, metadata["feature_order"]], target, evaluation,
    )
    test_source = "Authenticated saved historical report" if (
        test is evaluation.get("held_out") and roc is evaluation.get("roc")
    ) else (
        "Inference from verified artifact on the previously evaluated partition"
    )
    record = ModelRecord(
        name, algorithm, configuration, feature_set, "bundled-v1", result, cv, cv_source,
        test, roc, test_source, name not in HISTORICAL_SUBSETS and not fold_local,
    )
    records[name] = record
    return record


def workspace_versions():
    """List available version identifiers for subsequent authentication."""
    if not is_admin():
        raise PermissionError("Administrator access is required to list workspace versions.")
    root = MODEL_DIRECTORY / "versions"
    if root.is_symlink() or not root.is_dir():
        return []
    candidates = []
    for directory in sorted(root.iterdir()):
        if directory.is_symlink() or not directory.is_dir():
            continue
        for name in EXPERIMENT_KEYS:
            if all((directory / path.name).is_file() for path in artifact_paths(name)):
                candidates.append((name, directory.name))
    return candidates


def resolve_experiment(name, version_id, dataset):
    """Read a signed workspace version as an experiment, outside the public ranking."""
    if not is_admin():
        raise PermissionError("Administrator access is required to inspect workspace versions.")
    result = load_model(name, dataset.fingerprint, version_id=version_id)
    features, target = dataset.test
    test, roc = restore_held_out_metrics(
        result.model, features.loc[:, result.metadata["feature_order"]], target, result.evaluation,
    )
    correction = name in (FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED)
    algorithm = "Gaussian Naive Bayes" if correction else next(item for item in ALGORITHMS if item in name)
    return ModelRecord(
        name, algorithm, "Baseline" if "Baseline" in name else "Tuned",
        "Fold-local 7" if correction else f"{len(result.metadata['feature_order'])} features",
        version_id, result, cv_evidence(result.evaluation, dataset.training[1]),
        result.evaluation.get("cv_source", "Workspace experiment"), test, roc,
        "Previously evaluated test partition", False,
    )


def compare_bundles(dataset):
    """Return verified rows and configuration-specific errors for the comparison."""
    records, errors = {}, {}
    for name in REVIEWED_MODEL_NAMES:
        try:
            records[name] = resolve_bundle(name, dataset)
        except (OSError, ValueError, EOFError) as error:
            errors[name] = str(error)
    return records, errors


def select_best(records):
    """Rank eligible models by training CV macro F1, then accuracy, then name."""
    eligible = [
        row for row in records.values()
        if row.eligible and {"f1_macro", "accuracy"} <= row.cv.keys()
    ]
    return min(eligible, key=lambda row: (-row.cv["f1_macro"]["mean"], -row.cv["accuracy"]["mean"], row.name),
               default=None)


def activate_bundle(name, dataset):
    """Approve the verified winner for the current server mode."""
    if not is_admin():
        raise PermissionError("Administrator access is required to activate a model.")
    record = resolve_bundle(name, dataset)
    records, errors = compare_bundles(dataset)
    best = select_best(records)
    if errors or best is None or record.reference() != best.reference():
        raise ValueError("Activate the verified training-CV winner from a complete comparison.")
    approval_path = APPROVAL_PATH
    if approval_path.is_symlink() or approval_path.parent.is_symlink():
        raise ValueError("Invalid model activation path.")
    with NamedTemporaryFile(dir=approval_path.parent, delete=False) as file:
        staged = Path(file.name)
        file.write(json.dumps(record.reference(), sort_keys=True).encode("utf-8"))
    try:
        staged.replace(approval_path)
    finally:
        staged.unlink(missing_ok=True)
    return record


def approved_model(dataset):
    """Read the exact version activated by an administrator and verify its identity."""
    approval_path = APPROVAL_PATH
    if approval_path.is_symlink() or approval_path.parent.is_symlink():
        raise ValueError("Invalid model activation path.")
    if approval_path.is_file():
        reference = json.loads(approval_path.read_bytes())
    elif RELEASE_APPROVAL is None:
        return None
    else:
        reference = RELEASE_APPROVAL
    if not isinstance(reference, dict) or reference.get("version") != "bundled-v1":
        raise ValueError("Invalid model activation metadata.")
    record = resolve_bundle(reference.get("name"), dataset)
    if not record.eligible or reference != record.reference():
        raise ValueError("The approved version is stale or does not match its verified artifact.")
    return record


def show_approved_model(dataset, *, public=False):
    """Render a shared status message for public consumers of the registry."""
    try:
        return approved_model(dataset)
    except (OSError, ValueError, EOFError) as error:
        if public:
            st.error("The approved model could not be verified. Contact a project administrator.")
        else:
            st.error(f"The approved model could not be verified. {error}")
        return None
