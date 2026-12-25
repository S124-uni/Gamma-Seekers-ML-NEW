"""Preserve the notebook experiment and support fold-local feature selection."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from utils.preprocessing import FEATURE_COLUMNS

FOLD_LOCAL_BASELINE = "Baseline Gaussian NB (Fold-local 7 Features)"
FOLD_LOCAL_TUNED = "Tuned Gaussian NB (Fold-local 7 Features)"


class ClassCorrelationSelector(TransformerMixin, BaseEstimator):
    """Remove redundant columns using within-class correlations from fit rows."""

    def __init__(self, n_features=7):
        self.n_features = n_features

    def fit(self, features, target):
        if tuple(features.columns) != FEATURE_COLUMNS:
            raise ValueError("Expected all ten MAGIC columns in their recorded order.")
        if not 1 <= self.n_features <= len(FEATURE_COLUMNS):
            raise ValueError("Invalid number of retained features.")
        if not features.index.equals(target.index):
            raise ValueError("Measurements and labels must be index-aligned.")

        gamma = features.loc[target.eq(0)]
        hadron = features.loc[target.eq(1)]
        redundancy = np.maximum(
            gamma.corr().abs().fillna(0).to_numpy(),
            hadron.corr().abs().fillna(0).to_numpy(),
        )
        scale = features.std(ddof=0).replace(0, np.inf)
        separation = ((gamma.mean() - hadron.mean()).abs() / scale).to_numpy()
        retained = list(range(len(FEATURE_COLUMNS)))
        while len(retained) > self.n_features:
            # Canonical feature order breaks correlation ties.
            first, second = max(
                ((i, j) for i in retained for j in retained if i < j),
                key=lambda pair: redundancy[pair],
            )
            # Keep the member with larger standardized class separation.
            drop = first if separation[first] < separation[second] else second
            retained.remove(drop)
        self.feature_names_in_ = np.asarray(FEATURE_COLUMNS, dtype=object)
        self.n_features_in_ = len(FEATURE_COLUMNS)
        self.selected_features_ = tuple(FEATURE_COLUMNS[index] for index in retained)
        return self

    def transform(self, features):
        check_is_fitted(self, "selected_features_")
        if tuple(features.columns) != tuple(self.feature_names_in_):
            raise ValueError("Input features or order differ from the training schema.")
        return features.loc[:, list(self.selected_features_)]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_features_")
        if input_features is not None and tuple(input_features) != tuple(self.feature_names_in_):
            raise ValueError("Input features differ from the training schema.")
        return np.asarray(self.selected_features_, dtype=object)


def fold_local_model():
    """Fit the selector inside training folds by keeping it in the pipeline."""
    return Pipeline([("selection", ClassCorrelationSelector()), ("nb", GaussianNB())])
