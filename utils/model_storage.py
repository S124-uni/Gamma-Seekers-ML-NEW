"""Save local fitted estimators and load authenticated local or submission artifacts."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import hmac
import json
from pathlib import Path
import secrets
import sys
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4

import joblib
from sklearn.utils.validation import check_is_fitted

from models.fold_local_nb import FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED
from models.naive_bayes import (
    GAUSSIAN_NB_ALL_BASELINE_NAME,
    GAUSSIAN_NB_ALL_NAME,
    GAUSSIAN_NB_SELECTED_BASELINE_NAME,
    GAUSSIAN_NB_SELECTED_NAME,
)
from models.recorded_models import recorded_feature_columns, recorded_model
from utils.cv_protocol import search_statistics
from utils.preprocessing import RANDOM_STATE, TARGET_ENCODING, TEST_SIZE
from utils.session_dataset import MODEL_RESULT_KEYS


MODEL_DIRECTORY = Path(__file__).resolve().parents[1] / "saved_models"
SUBMISSION_DIRECTORY = MODEL_DIRECTORY / "submission"
KEY_NAME = ".artifact_key"
WRITE_LOCK = Lock()
RESULT_FIELDS = (
    "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std",
    "training_accuracy", "duration_seconds", "validation_metrics",
)


@dataclass(frozen=True)
class SavedModelResult:
    model: object
    evaluation: dict
    metadata: dict | None = None
    metadata_digest: str | None = None
    version_id: str | None = None


def artifact_paths(name: str) -> tuple[Path, Path]:
    """Use fixed local names for the supported configurations."""
    if name not in MODEL_RESULT_KEYS and name not in (FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED):
        raise ValueError("Unsupported saved model.")
    stem = name.lower().replace(" ", "_")
    # Keep legacy exports separate from authenticated workspace files.
    if name == GAUSSIAN_NB_ALL_NAME:
        stem = "gaussian_nb_all"
    elif name == GAUSSIAN_NB_SELECTED_NAME:
        stem = "gaussian_nb_selected"
    elif name == GAUSSIAN_NB_ALL_BASELINE_NAME:
        stem = "gaussian_nb_all_baseline"
    elif name == GAUSSIAN_NB_SELECTED_BASELINE_NAME:
        stem = "gaussian_nb_selected_baseline"
    return MODEL_DIRECTORY / f"{stem}.joblib", MODEL_DIRECTORY / f"{stem}.json"


def compatibility(
    name: str, fingerprint: str, feature_order: tuple[str, ...] | None = None
) -> dict:
    """Describe the dataset, schema, and runtime expected by a stored model."""
    expected_order = recorded_feature_columns(name)
    if feature_order is not None and tuple(feature_order) != expected_order:
        raise ValueError("The model feature order does not match its recorded configuration.")
    return {
        "format_version": 1,
        "model_name": name,
        "dataset_fingerprint": fingerprint,
        "feature_order": list(expected_order),
        "target_encoding": TARGET_ENCODING,
        "preprocessing": {
            "drop_columns": ["Unnamed: 0"],
            "drop_exact_duplicates": True,
            "missing_values": "reject",
            "scaling": "StandardScaler" if name.endswith("SVM") else None,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratify": "target",
        },
        "versions": {
            **({"xgboost": version("xgboost")} if name.endswith("XGBoost") else {}),
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            **{package: version(package) for package in ("scikit-learn", "joblib", "numpy", "scipy", "pandas")},
        },
    }


def recorded_evaluation(result) -> dict:
    """Collect existing diagnostics without fitting or evaluating another model."""
    if isinstance(result, SavedModelResult):
        return dict(result.evaluation)
    evaluation = {field: getattr(result, field) for field in RESULT_FIELDS if hasattr(result, field)}
    if hasattr(result, "feature_columns"):
        evaluation["feature_columns"] = list(result.feature_columns)
    if hasattr(result, "folds"):
        evaluation["folds"] = [asdict(fold) for fold in result.folds]
    if hasattr(result, "top_candidates"):
        evaluation["top_candidates"] = result.top_candidates().to_dict(orient="records")
    if hasattr(result, "search"):
        search = result.search
        evaluation["original_search"] = search_export(search)
        evaluation["cv_metrics"] = search_statistics(search.cv_results_, search.best_index_)
        for field, scorer in (("accuracy_std", "accuracy"), ("macro_f1_std", "f1_macro")):
            evaluation[field] = float(search.cv_results_[f"std_test_{scorer}"][search.best_index_])
    return evaluation


def search_export(search) -> dict:
    """Preserve the full original candidate and per-fold results as JSON data."""
    return {
        "provenance": "original GridSearchCV run",
        "parameter_grid": search.param_grid,
        "refit_metric": search.refit,
        "folds": search.n_splits_,
        "best_index": search.best_index_,
        "best_parameters": search.best_params_,
        "best_score": search.best_score_,
        "cv_results": search.cv_results_,
    }


def search_export_bytes(search) -> bytes:
    """Serialize a completed search for download without fitting anything."""
    return _json_bytes(search_export(search))


def _json_bytes(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, default=lambda item: item.tolist()).encode("utf-8")


def _trust_key(create: bool = False) -> bytes:
    path = MODEL_DIRECTORY / KEY_NAME
    if MODEL_DIRECTORY.is_symlink() or path.is_symlink():
        raise ValueError("The local model trust directory or key is a symbolic link.")
    if create and not path.exists():
        try:
            with path.open("xb") as key_file:
                key_file.write(secrets.token_bytes(32))
        except FileExistsError:
            pass
    if not path.is_file():
        raise ValueError("Local model trust key is missing. Only artifacts saved by this workspace are accepted.")
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError("Local model trust key is invalid.")
    return key


def _parameters(name: str, model) -> dict:
    """Represent pipeline steps and the XGBoost missing sentinel in strict JSON."""
    if hasattr(model, "steps"):
        return {"steps": [
            [key, type(step).__name__, step.get_params()] for key, step in model.steps
        ]}
    parameters = model.get_params()
    if name.endswith("XGBoost") and parameters["missing"] != parameters["missing"]:
        parameters["missing"] = "NaN"
    return parameters


def _validate_model(name: str, model, parameters: dict, *, strict=True) -> None:
    expected = recorded_model(name)
    is_gaussian_nb = name in {
        GAUSSIAN_NB_ALL_NAME, GAUSSIAN_NB_SELECTED_NAME,
        GAUSSIAN_NB_ALL_BASELINE_NAME, GAUSSIAN_NB_SELECTED_BASELINE_NAME,
    }
    if type(model) is not type(expected) or (
        strict and not is_gaussian_nb and parameters != _parameters(name, expected)
    ):
        raise ValueError("The estimator or hyperparameters do not match the recorded configuration.")
    if hasattr(expected, "steps") and [(key, type(step)) for key, step in model.steps] != [
        (key, type(step)) for key, step in expected.steps
    ]:
        raise ValueError("The estimator or hyperparameters do not match the recorded configuration.")
    if parameters != _parameters(name, model):
        raise ValueError("Recorded hyperparameters do not match the fitted estimator.")
    check_is_fitted(model)
    expected_features = recorded_feature_columns(name)
    if (
        tuple(getattr(model, "feature_names_in_", ())) != expected_features
        or set(getattr(model, "classes_", ())) != set(TARGET_ENCODING.values())
    ):
        raise ValueError("The fitted estimator's feature order or encoded classes are incompatible.")


def save_model(name: str, model, fingerprint: str, evaluation: dict) -> Path:
    """Write a compressed joblib artifact and a signed metadata sidecar."""
    return _save_model(name, model, fingerprint, evaluation)


def _version_paths(name, version_id):
    if len(version_id) != 32 or any(char not in "0123456789abcdef" for char in version_id):
        raise ValueError("Invalid model version identifier.")
    root = MODEL_DIRECTORY / "versions"
    directory = root / version_id
    if any(path.is_symlink() for path in (MODEL_DIRECTORY, root, directory)):
        raise ValueError("Invalid version directory.")
    return tuple(directory / path.name for path in artifact_paths(name))


def save_version(name, model, fingerprint, evaluation):
    """Create a new signed version and authenticate it immediately after saving."""
    version_id = uuid4().hex
    path, _ = _version_paths(name, version_id)
    path.parent.mkdir(parents=True, exist_ok=False)
    _save_model(name, model, fingerprint, evaluation, version_id=version_id)
    return load_model(name, fingerprint, version_id=version_id)


def _save_model(name, model, fingerprint, evaluation, *, version_id=None):
    path, sidecar = _version_paths(name, version_id) if version_id else artifact_paths(name)
    parameters = _parameters(name, model)
    _validate_model(name, model, parameters, strict=version_id is None)
    feature_order = tuple(model.feature_names_in_)
    buffer = BytesIO()
    joblib.dump(model, buffer, compress=3)
    artifact = buffer.getvalue()
    saved_evaluation = dict(evaluation)
    saved_evaluation.setdefault("feature_columns", list(feature_order))
    saved_evaluation["hyperparameters"] = parameters
    metadata = {
        **compatibility(name, fingerprint, feature_order),
        "hyperparameters": parameters,
        "evaluation": saved_evaluation,
        "artifact_sha256": sha256(artifact).hexdigest(),
    }
    if version_id is not None:
        metadata["version_id"] = version_id
    if name in (FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED):
        metadata["selected_features"] = list(model.named_steps["selection"].selected_features_)
    payload = _json_bytes(metadata)
    with WRITE_LOCK:
        MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
        signature = hmac.digest(_trust_key(create=True), payload, "sha256").hex()
        for destination, contents in ((path, artifact), (sidecar, _json_bytes({
            "metadata": json.loads(payload), "signature": signature,
        }))):
            with NamedTemporaryFile(dir=MODEL_DIRECTORY, suffix=".tmp", delete=False) as temporary:
                temporary.write(contents)
                staged = Path(temporary.name)
            try:
                staged.replace(destination)
            finally:
                staged.unlink(missing_ok=True)
    return path


def load_model(name: str, fingerprint: str, *, bundled=False, version_id=None) -> SavedModelResult:
    """Authenticate and validate the exact bytes before joblib deserializes them."""
    if bundled and version_id is not None:
        raise ValueError("Choose either a bundled model or a workspace version.")
    path, sidecar = _version_paths(name, version_id) if version_id is not None else artifact_paths(name)
    # Local saves keep their HMAC trust model. The reviewed Git checkout pins
    # the distributed sidecars, so recipients need no private key.
    submission = bundled or (version_id is None and not any(
        file.exists() or file.is_symlink() for file in (path, sidecar)
    ))
    if submission:
        path, sidecar = (SUBMISSION_DIRECTORY / file.name for file in (path, sidecar))
    if path.is_symlink() or sidecar.is_symlink() or not path.is_file() or not sidecar.is_file():
        raise ValueError("Saved model or metadata is missing or is not a regular local file.")
    payload = sidecar.read_bytes()
    if submission:
        if SUBMISSION_DIRECTORY.is_symlink():
            raise ValueError("The submission model directory is a symbolic link.")
        from utils.submission_artifacts import METADATA_SHA256

        if sha256(payload).hexdigest() != METADATA_SHA256.get(sidecar.name):
            raise ValueError("Submission metadata does not match the reviewed artifact digest.")
    envelope = json.loads(payload)
    if not isinstance(envelope, dict) or not isinstance(envelope.get("metadata"), dict):
        raise ValueError("Saved model metadata is invalid.")
    metadata = envelope["metadata"]
    if not submission:
        signature = envelope.get("signature")
        expected_signature = hmac.digest(_trust_key(), _json_bytes(metadata), "sha256").hex()
        if not isinstance(signature, str) or not hmac.compare_digest(
            expected_signature.encode("ascii"), signature.encode("utf-8")
        ):
            raise ValueError("Saved model metadata failed local authentication.")
    if version_id is not None and metadata.get("version_id") != version_id:
        raise ValueError("Saved model version does not match its authenticated metadata.")
    expected_compatibility = compatibility(name, fingerprint)
    for field, value in expected_compatibility.items():
        if metadata.get(field) != value:
            raise ValueError(f"Saved model is incompatible or stale ({field} differs).")
    parameters = metadata.get("hyperparameters")
    is_gaussian_nb = name in {
        GAUSSIAN_NB_ALL_NAME, GAUSSIAN_NB_SELECTED_NAME,
        GAUSSIAN_NB_ALL_BASELINE_NAME, GAUSSIAN_NB_SELECTED_BASELINE_NAME,
    }
    if (
        not isinstance(parameters, dict)
        or (version_id is None and not is_gaussian_nb and parameters != _parameters(name, recorded_model(name)))
        or not isinstance(metadata.get("evaluation"), dict)
        or (
            is_gaussian_nb
            and (
                metadata["evaluation"].get("feature_columns") != expected_compatibility["feature_order"]
                or metadata["evaluation"].get("hyperparameters") != parameters
            )
        )
    ):
        raise ValueError("Saved hyperparameters or evaluation metadata are incompatible.")
    artifact = path.read_bytes()
    if sha256(artifact).hexdigest() != metadata.get("artifact_sha256"):
        raise ValueError("Saved model bytes failed the integrity check.")
    model = joblib.load(BytesIO(artifact))
    _validate_model(name, model, parameters, strict=version_id is None)
    if name in (FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED):
        selected = tuple(model.named_steps["selection"].selected_features_)
        if len(selected) != 7 or selected != tuple(metadata.get("selected_features", ())):
            raise ValueError("Selected features differ from authenticated metadata.")
    return SavedModelResult(model, metadata["evaluation"], metadata, sha256(payload).hexdigest(), version_id)
