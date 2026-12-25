"""Evaluate the baseline decision tree using the training partition."""

from dataclasses import dataclass
from math import isclose
from statistics import mean, pstdev
from time import perf_counter

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV

from utils.cv_protocol import CV_SCORING
from sklearn.tree import DecisionTreeClassifier

from utils.preprocessing import (
    RANDOM_STATE,
    TARGET_ENCODING,
    clean_dataset,
    load_dataset,
    make_cv,
    separate_features_target,
    split_dataset,
)


CLASS_LABELS = (TARGET_ENCODING["g"], TARGET_ENCODING["h"])
PARAMETER_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 5, 10, 15, 20, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5, 10],
}


@dataclass(frozen=True)
class ClassScores:
    """One-vs-rest counts and scores for a class."""

    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else 0.0


@dataclass(frozen=True)
class FoldResult:
    """Verified metrics for a single validation fold."""

    training_records: int
    gamma: ClassScores
    hadron: ClassScores

    @property
    def confusion(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return ((self.gamma.tp, self.gamma.fn), (self.hadron.fn, self.hadron.tp))

    @property
    def correct(self) -> int:
        return self.gamma.tp + self.hadron.tp

    @property
    def incorrect(self) -> int:
        return self.gamma.fn + self.hadron.fn

    @property
    def validation_records(self) -> int:
        return self.correct + self.incorrect

    @property
    def accuracy(self) -> float:
        return self.correct / self.validation_records

    @property
    def macro_f1(self) -> float:
        return mean((self.gamma.f1, self.hadron.f1))


@dataclass(frozen=True)
class BaselineResult:
    """Fitted tree and scores from the training partition."""

    model: DecisionTreeClassifier
    folds: tuple[FoldResult, ...]
    accuracy_mean: float
    accuracy_std: float
    macro_f1_mean: float
    macro_f1_std: float
    training_accuracy: float
    training_correct: int
    training_records: int
    duration_seconds: float

    @property
    def overfitting_gap(self) -> float:
        return self.training_accuracy - self.accuracy_mean


def load_training_partition() -> tuple[pd.DataFrame, pd.Series]:
    """Prepare the dataset and return only the shared training partition."""
    cleaned = clean_dataset(load_dataset())
    features, target = separate_features_target(cleaned)
    x_train, _, y_train, _ = split_dataset(features, target)
    return x_train, y_train


def score_fold(actual: pd.Series, predicted, training_records: int) -> FoldResult:
    """Compute fold metrics from prediction counts and check them against scikit-learn."""
    gamma, hadron = CLASS_LABELS
    gg = int(((actual == gamma) & (predicted == gamma)).sum())
    gh = int(((actual == gamma) & (predicted == hadron)).sum())
    hg = int(((actual == hadron) & (predicted == gamma)).sum())
    hh = int(((actual == hadron) & (predicted == hadron)).sum())
    fold = FoldResult(training_records, ClassScores(gg, hg, gh), ClassScores(hh, gh, hg))

    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=CLASS_LABELS, zero_division=0
    )
    manual = (
        fold.accuracy, fold.macro_f1,
        fold.gamma.precision, fold.hadron.precision,
        fold.gamma.recall, fold.hadron.recall, fold.gamma.f1, fold.hadron.f1,
    )
    reference = (
        accuracy_score(actual, predicted),
        f1_score(actual, predicted, labels=CLASS_LABELS, average="macro", zero_division=0),
        *precision, *recall, *f1,
    )
    expected_matrix = confusion_matrix(actual, predicted, labels=CLASS_LABELS)
    if (
        fold.confusion != tuple(map(tuple, expected_matrix))
        or not all(isclose(a, b, abs_tol=1e-12) for a, b in zip(manual, reference))
    ):
        raise ValueError("A manual fold calculation disagrees with scikit-learn.")
    return fold


def train_baseline(x_train: pd.DataFrame, y_train: pd.Series) -> BaselineResult:
    """Cross-validate and fit the baseline, timing both steps and training scoring."""
    start = perf_counter()

    model = DecisionTreeClassifier(random_state=RANDOM_STATE)
    folds = []
    for fit_rows, validation_rows in make_cv().split(x_train, y_train):
        fold_model = clone(model).fit(x_train.iloc[fit_rows], y_train.iloc[fit_rows])
        predicted = fold_model.predict(x_train.iloc[validation_rows])
        folds.append(score_fold(y_train.iloc[validation_rows], predicted, len(fit_rows)))

    model.fit(x_train, y_train)
    predicted = model.predict(x_train)
    training_correct = int((y_train == predicted).sum())
    training_accuracy = training_correct / len(y_train)
    if not isclose(training_accuracy, accuracy_score(y_train, predicted), abs_tol=1e-12):
        raise ValueError("Manual training accuracy disagrees with scikit-learn.")

    duration = perf_counter() - start
    accuracy = [fold.accuracy for fold in folds]
    macro_f1 = [fold.macro_f1 for fold in folds]
    return BaselineResult(
        model=model,
        folds=tuple(folds),
        accuracy_mean=mean(accuracy),
        accuracy_std=pstdev(accuracy),
        macro_f1_mean=mean(macro_f1),
        macro_f1_std=pstdev(macro_f1),
        training_accuracy=training_accuracy,
        training_correct=training_correct,
        training_records=len(y_train),
        duration_seconds=duration,
    )


@dataclass(frozen=True)
class TunedResult:
    """Grid search results and the estimator refitted on all training records."""

    search: GridSearchCV
    training_accuracy: float
    duration_seconds: float

    @property
    def model(self) -> DecisionTreeClassifier:
        return self.search.best_estimator_

    @property
    def accuracy_mean(self) -> float:
        return float(self.search.cv_results_["mean_test_accuracy"][self.search.best_index_])

    @property
    def macro_f1_mean(self) -> float:
        return float(self.search.best_score_)

    def top_candidates(self) -> pd.DataFrame:
        """Rank by macro F1, keeping grid order for equal ranks."""
        scores = pd.DataFrame(self.search.cv_results_)
        top = scores.sort_values("rank_test_f1_macro", kind="stable").head(10)
        parameters = pd.DataFrame(top["params"].tolist(), dtype=object)
        parameters["max_depth"] = parameters["max_depth"].map(
            lambda depth: "None" if depth is None else str(depth)
        )
        return parameters.assign(
            **{
                "Macro F1 rank": top["rank_test_f1_macro"].to_numpy(),
                "Mean CV Macro F1": top["mean_test_f1_macro"].to_numpy(),
                "Macro F1 SD": top["std_test_f1_macro"].to_numpy(),
                "Mean CV Accuracy": top["mean_test_accuracy"].to_numpy(),
            }
        )


def tune_decision_tree(x_train: pd.DataFrame, y_train: pd.Series) -> TunedResult:
    """Select and refit by macro F1 while recording accuracy on the same folds."""
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        PARAMETER_GRID,
        scoring=CV_SCORING,
        cv=make_cv(),
        refit="f1_macro",
        error_score="raise",
    )
    start = perf_counter()
    search.fit(x_train, y_train)
    duration = perf_counter() - start
    return TunedResult(search, search.best_estimator_.score(x_train, y_train), duration)


def main() -> None:
    """Report cross-validation scores and full-partition training accuracy."""
    x_train, y_train = load_training_partition()
    result = train_baseline(x_train, y_train)
    print(f"Baseline decision tree with {len(x_train):,} training records")
    print("Stratified 5-fold cross-validation (mean and standard deviation):")
    print(f"  Accuracy: {result.accuracy_mean:.4f} (SD {result.accuracy_std:.4f})")
    print(f"  Macro F1-score: {result.macro_f1_mean:.4f} (SD {result.macro_f1_std:.4f})")
    print(f"Training accuracy: {result.training_accuracy:.4f}")


if __name__ == "__main__":
    main()
