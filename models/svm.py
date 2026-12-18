from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from models.grid_training import train_grid


def build_svm():
    return Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf"))])


def train_svm(features, labels):
    return train_grid(build_svm(), {"svc__C": [0.1, 1, 10]}, features, labels)


if __name__ == "__main__":
    from utils.dataset import evaluate_and_save

    evaluate_and_save("Tuned SVM", train_svm)
