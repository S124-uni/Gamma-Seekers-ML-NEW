from xgboost import XGBClassifier

from models.grid_training import train_grid
from utils.preprocessing import RANDOM_STATE


def build_xgboost():
    return XGBClassifier(random_state=RANDOM_STATE)


def train_xgboost(features, labels):
    grid = {"max_depth": [3, 6], "n_estimators": [100, 200]}
    return train_grid(build_xgboost(), grid, features, labels)


if __name__ == "__main__":
    from utils.dataset import evaluate_and_save

    evaluate_and_save("Tuned XGBoost", train_xgboost)
