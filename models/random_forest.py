"""Train and tune Random Forest models on the shared training partition."""

from dataclasses import dataclass
from os import cpu_count
from statistics import mean, pstdev
from time import perf_counter

import pandas as pd
from joblib import parallel_config
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from utils.cv_protocol import CV_SCORING

from models.decision_tree import FoldResult, score_fold
from utils.model_evaluation import classification_metrics
from utils.preprocessing import RANDOM_STATE, make_cv


PARAMETER_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
}


@dataclass(frozen=True)
class RandomForestResult:
    """Fitted model, five fold scores, and pooled out-of-fold metrics."""

    model: RandomForestClassifier
    folds: tuple[FoldResult, ...]
    accuracy_mean: float
    accuracy_std: float
    macro_f1_mean: float
    macro_f1_std: float
    training_accuracy: float
    duration_seconds: float
    validation_metrics: dict


def train_baseline(x_train: pd.DataFrame, y_train: pd.Series) -> RandomForestResult:
    """Fit one forest per validation fold, then fit the prediction model on all training rows."""
    start = perf_counter()
    model = RandomForestClassifier(random_state=RANDOM_STATE)
    folds = []
    out_of_fold = pd.Series(index=y_train.index, dtype="int64")
    for fit_rows, validation_rows in make_cv().split(x_train, y_train):
        fold_model = clone(model).fit(x_train.iloc[fit_rows], y_train.iloc[fit_rows])
        predicted = fold_model.predict(x_train.iloc[validation_rows])
        out_of_fold.iloc[validation_rows] = predicted
        folds.append(score_fold(y_train.iloc[validation_rows], predicted, len(fit_rows)))

    model.fit(x_train, y_train)
    training_accuracy = model.score(x_train, y_train)
    validation_metrics = classification_metrics(y_train, out_of_fold.astype("int64"))
    accuracies = [fold.accuracy for fold in folds]
    macro_f1_scores = [fold.macro_f1 for fold in folds]
    return RandomForestResult(
        model=model,
        folds=tuple(folds),
        accuracy_mean=mean(accuracies),
        accuracy_std=pstdev(accuracies),
        macro_f1_mean=mean(macro_f1_scores),
        macro_f1_std=pstdev(macro_f1_scores),
        training_accuracy=training_accuracy,
        duration_seconds=perf_counter() - start,
        validation_metrics=validation_metrics,
    )


@dataclass(frozen=True)
class TunedRandomForestResult:
    """Search results and the forest refitted under the best macro F1 configuration."""

    search: GridSearchCV
    training_accuracy: float
    duration_seconds: float

    @property
    def model(self) -> RandomForestClassifier:
        return self.search.best_estimator_

    def best_fold_statistic(self, statistic: str, metric: str) -> float:
        scores = self.search.cv_results_[f"{statistic}_test_{metric}"]
        return float(scores[self.search.best_index_])

    @property
    def accuracy_mean(self) -> float:
        return self.best_fold_statistic("mean", "accuracy")

    @property
    def accuracy_std(self) -> float:
        return self.best_fold_statistic("std", "accuracy")

    @property
    def macro_f1_mean(self) -> float:
        return self.best_fold_statistic("mean", "f1_macro")

    @property
    def macro_f1_std(self) -> float:
        return self.best_fold_statistic("std", "f1_macro")

    def top_candidates(self) -> pd.DataFrame:
        """Sort by mean CV macro F1 and retain grid order for tied candidates."""
        scores = pd.DataFrame(self.search.cv_results_)
        top = scores.sort_values("rank_test_f1_macro", kind="stable").head(10)
        parameters = pd.DataFrame(top["params"].tolist(), dtype=object)
        parameters["max_depth"] = parameters["max_depth"].map(
            lambda depth: "None" if depth is None else str(depth)
        )
        return parameters.assign(**{
            "Macro F1 rank": top["rank_test_f1_macro"].to_numpy(),
            "Mean CV Macro F1": top["mean_test_f1_macro"].to_numpy(),
            "Macro F1 SD": top["std_test_f1_macro"].to_numpy(),
            "Mean CV Accuracy": top["mean_test_accuracy"].to_numpy(),
            "Accuracy SD": top["std_test_accuracy"].to_numpy(),
        })


def tune_random_forest(x_train: pd.DataFrame, y_train: pd.Series) -> TunedRandomForestResult:
    """Search on training folds only, evaluating both metrics on each fit."""
    workers = min(4, cpu_count() or 1)
    search = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        PARAMETER_GRID,
        scoring=CV_SCORING,
        cv=make_cv(),
        refit="f1_macro",
        n_jobs=workers,
        pre_dispatch=workers,
        error_score="raise",
    )
    start = perf_counter()
    # Parallelize candidate fits, keeping each individual forest single-threaded.
    with parallel_config(backend="threading"):
        search.fit(x_train, y_train)
    return TunedRandomForestResult(
        search, search.best_estimator_.score(x_train, y_train), perf_counter() - start
    )
