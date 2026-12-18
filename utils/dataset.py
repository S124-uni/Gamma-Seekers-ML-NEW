"""Command-line access to the same preprocessing and storage as Streamlit."""

from hashlib import sha256
from io import BytesIO

import pandas as pd

from utils.model_evaluation import classification_metrics, roc_metrics
from utils.model_storage import load_model, recorded_evaluation, save_model
from utils.preprocessing import DATA_PATH, clean_dataset, separate_features_target, split_dataset


def load_dataset(source=DATA_PATH):
    data = clean_dataset(pd.read_csv(source))
    return split_dataset(*separate_features_target(data))


def evaluate_and_save(name, trainer):
    raw = DATA_PATH.read_bytes()
    fingerprint = sha256(raw).hexdigest()
    x_train, x_test, y_train, y_test = load_dataset(BytesIO(raw))
    result = trainer(x_train, y_train)
    search = result.search
    print("Best parameters:", search.best_params_)
    for metric in ("accuracy", "f1", "f1_macro"):
        mean = search.cv_results_[f"mean_test_{metric}"][search.best_index_]
        std = search.cv_results_[f"std_test_{metric}"][search.best_index_]
        print(f"CV {metric}: mean={mean:.6f}, std={std:.6f}")

    held_out = classification_metrics(y_test, result.model.predict(x_test))
    roc = roc_metrics(result.model, x_test, y_test)
    print("Test accuracy:", held_out["accuracy"])
    print("Hadron:", held_out["report"]["Hadron (1)"])
    print("Rows actual, columns predicted (Gamma, Hadron):", held_out["matrix"])
    print("ROC AUC:", roc["auc"])

    evaluation = recorded_evaluation(result)
    evaluation.update(held_out=held_out, roc=roc)
    print("Saved:", save_model(name, result.model, fingerprint, evaluation))
    restored = load_model(name, fingerprint).model
    event = x_test.iloc[[0]]
    if restored.predict(event)[0] != result.model.predict(event)[0]:
        raise RuntimeError("Prediction changed after reloading the model")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(roc["fpr"], roc["tpr"], label=f"{name} (AUC = {roc['auc']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(title="Test ROC (Hadron positive)", xlabel="False positive rate",
           ylabel="True positive rate")
    ax.legend()
    fig.savefig(f"{name.lower()}_roc.png", dpi=150)
    plt.show()
