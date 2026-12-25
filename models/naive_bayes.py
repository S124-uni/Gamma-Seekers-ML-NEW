"""Train and tune Gaussian Naive Bayes models on the shared training partition."""

from dataclasses import dataclass
from statistics import mean, pstdev
from time import perf_counter

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

from utils.cv_protocol import CV_SCORING
from sklearn.naive_bayes import GaussianNB

from models.decision_tree import FoldResult, score_fold
from utils.model_evaluation import classification_metrics
from utils.preprocessing import FEATURE_COLUMNS, make_cv


# The notebook-selected configuration removes fLength, fConc, and fConc1.
ALL_FEATURES = FEATURE_COLUMNS
NOTEBOOK_SELECTED_FEATURES = tuple(
    feature for feature in FEATURE_COLUMNS if feature not in {"fLength", "fConc", "fConc1"}
)
FEATURE_CONFIGURATIONS = {
    "All 10 features": ALL_FEATURES,
    "Notebook selected 7 features": NOTEBOOK_SELECTED_FEATURES,
}
GAUSSIAN_NB_ALL_NAME = "Gaussian Naive Bayes (All 10 Features)"
GAUSSIAN_NB_SELECTED_NAME = "Gaussian Naive Bayes (Selected 7 Features)"
# Keep the existing names for the tuned submission configurations.
GAUSSIAN_NB_ALL_BASELINE_NAME = "Gaussian Naive Bayes (All 10 Features) — Baseline"
GAUSSIAN_NB_SELECTED_BASELINE_NAME = "Gaussian Naive Bayes (Selected 7 Features) — Baseline"
PARAMETER_GRID = {"var_smoothing": [10.0 ** (-12 + step * 0.5) for step in range(13)]}


def _select_features(features: pd.DataFrame, feature_columns: tuple[str, ...]) -> pd.DataFrame:
    """Validate an explicit feature configuration and preserve its column order."""
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Feature columns must be a non-empty sequence without duplicates.")
    unknown = set(feature_columns) - set(FEATURE_COLUMNS)
    missing = set(feature_columns) - set(features.columns)
    if unknown or missing:
        raise ValueError(f"Invalid feature columns. Unknown: {sorted(unknown)}; missing: {sorted(missing)}.")
    return features.loc[:, list(feature_columns)]


@dataclass(frozen=True)
class GaussianNBResult:
    """Fitted estimator, five fold scores, pooled out-of-fold metrics, and feature set."""

    model: GaussianNB
    feature_columns: tuple[str, ...]
    folds: tuple[FoldResult, ...]
    accuracy_mean: float
    accuracy_std: float
    macro_f1_mean: float
    macro_f1_std: float
    training_accuracy: float
    duration_seconds: float
    validation_metrics: dict


def train_baseline(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    feature_columns: tuple[str, ...],
) -> GaussianNBResult:
    """Cross-validate and fit a baseline on an explicitly selected feature set."""
    selected = _select_features(x_train, feature_columns)
    start = perf_counter()
    model = GaussianNB()
    folds = []
    out_of_fold = pd.Series(index=y_train.index, dtype="int64")
    for fit_rows, validation_rows in make_cv().split(selected, y_train):
        fold_model = clone(model).fit(selected.iloc[fit_rows], y_train.iloc[fit_rows])
        predicted = fold_model.predict(selected.iloc[validation_rows])
        out_of_fold.iloc[validation_rows] = predicted
        folds.append(score_fold(y_train.iloc[validation_rows], predicted, len(fit_rows)))

    model.fit(selected, y_train)
    accuracies = [fold.accuracy for fold in folds]
    macro_f1_scores = [fold.macro_f1 for fold in folds]
    return GaussianNBResult(
        model=model,
        feature_columns=tuple(feature_columns),
        folds=tuple(folds),
        accuracy_mean=mean(accuracies),
        accuracy_std=pstdev(accuracies),
        macro_f1_mean=mean(macro_f1_scores),
        macro_f1_std=pstdev(macro_f1_scores),
        training_accuracy=model.score(selected, y_train),
        duration_seconds=perf_counter() - start,
        validation_metrics=classification_metrics(y_train, out_of_fold.astype("int64")),
    )


@dataclass(frozen=True)
class TunedGaussianNBResult:
    """Grid search results and the selected estimator refitted on training rows."""

    search: GridSearchCV
    feature_columns: tuple[str, ...]
    training_accuracy: float
    duration_seconds: float

    @property
    def model(self) -> GaussianNB:
        return self.search.best_estimator_

    @property
    def accuracy_mean(self) -> float:
        return float(self.search.cv_results_["mean_test_accuracy"][self.search.best_index_])

    @property
    def accuracy_std(self) -> float:
        return float(self.search.cv_results_["std_test_accuracy"][self.search.best_index_])

    @property
    def macro_f1_mean(self) -> float:
        return float(self.search.cv_results_["mean_test_f1_macro"][self.search.best_index_])

    @property
    def macro_f1_std(self) -> float:
        return float(self.search.cv_results_["std_test_f1_macro"][self.search.best_index_])

    def top_candidates(self) -> pd.DataFrame:
        """Return the best smoothing candidates, preserving grid order for ties."""
        scores = pd.DataFrame(self.search.cv_results_)
        top = scores.sort_values("rank_test_f1_macro", kind="stable").head(10)
        parameters = pd.DataFrame(top["params"].tolist())
        return parameters.assign(**{
            "Macro F1 rank": top["rank_test_f1_macro"].to_numpy(),
            "Mean CV Macro F1": top["mean_test_f1_macro"].to_numpy(),
            "Macro F1 SD": top["std_test_f1_macro"].to_numpy(),
            "Mean CV Accuracy": top["mean_test_accuracy"].to_numpy(),
            "Accuracy SD": top["std_test_accuracy"].to_numpy(),
        })


def tune_gaussian_nb(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    feature_columns: tuple[str, ...],
) -> TunedGaussianNBResult:
    """Tune var_smoothing on shared stratified folds and refit by macro F1."""
    selected = _select_features(x_train, feature_columns)
    search = GridSearchCV(
        GaussianNB(),
        PARAMETER_GRID,
        scoring=CV_SCORING,
        cv=make_cv(),
        refit="f1_macro",
        n_jobs=1,
        error_score="raise",
    )
    start = perf_counter()
    search.fit(selected, y_train)
    return TunedGaussianNBResult(
        search=search,
        feature_columns=tuple(feature_columns),
        training_accuracy=search.best_estimator_.score(selected, y_train),
        duration_seconds=perf_counter() - start,
    )
