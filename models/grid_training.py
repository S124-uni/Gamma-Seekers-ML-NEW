"""Training-only search shared by SVM and XGBoost."""

from dataclasses import dataclass
from time import perf_counter

from sklearn.model_selection import GridSearchCV

from utils.preprocessing import make_cv


@dataclass
class GridResult:
    search: GridSearchCV
    training_accuracy: float
    duration_seconds: float
    accuracy_mean: float
    macro_f1_mean: float

    @property
    def model(self):
        return self.search.best_estimator_


def train_grid(estimator, grid, features, labels) -> GridResult:
    # Select on binary Hadron F1, report macro F1 alongside the trees.
    search = GridSearchCV(
        estimator, grid, scoring=("accuracy", "f1", "f1_macro"),
        cv=make_cv(), refit="f1", error_score="raise",
    )
    start = perf_counter()
    search.fit(features, labels)
    accuracy = search.best_estimator_.score(features, labels)
    best = search.best_index_
    return GridResult(
        search, accuracy, perf_counter() - start,
        search.cv_results_["mean_test_accuracy"][best],
        search.cv_results_["mean_test_f1_macro"][best],
    )
