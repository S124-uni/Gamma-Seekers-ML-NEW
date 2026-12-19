from math import isfinite

import pandas as pd
import streamlit as st

from models.naive_bayes import GAUSSIAN_NB_ALL_NAME, GAUSSIAN_NB_SELECTED_NAME
from project_pages import PREDICTION
from utils.model_evaluation import CLASS_NAMES, classification_metrics, confusion_table, report_table
from utils.preprocessing import TARGET_ENCODING
from utils.session_dataset import Partition, get_model_results, get_session_dataset


def show_manual_prediction(model, training: Partition) -> None:
    """Preserve manual inputs and the optional labeled training example."""
    st.subheader("Manual Prediction")
    x_train, y_train = training
    x_train = x_train.loc[:, model.feature_names_in_]
    example, actual_class = x_train.iloc[0].to_dict(), int(y_train.iloc[0])
    if st.button("Load Training Example"):
        for feature, value in example.items():
            st.session_state[f"prediction_{feature}"] = float(value)
        st.session_state["prediction_example_loaded"] = True

    values = {}
    columns = st.columns(2)
    for index, feature in enumerate(model.feature_names_in_):
        values[feature] = columns[index % len(columns)].number_input(
            feature, step=0.0001, format="%.8f", key=f"prediction_{feature}"
        )

    # A known label applies only while the measurements match the loaded row.
    matches_example = st.session_state.get("prediction_example_loaded") and values == example
    if matches_example:
        st.caption(f"Actual class of the training example: {CLASS_NAMES[actual_class]}")

    if st.button("Predict Event", type="primary"):
        if not all(isfinite(value) for value in values.values()):
            st.error("Enter a finite number for each feature.")
            return
        event = pd.DataFrame([values], columns=model.feature_names_in_)
        try:
            predicted_class = model.predict(event)[0]
        except ValueError:
            st.error("The model could not classify these measurements. Check the feature values.")
            return
        st.success(f"Predicted class: {CLASS_NAMES[predicted_class]}")
        if matches_example:
            if predicted_class == actual_class:
                st.write("The prediction matches the example’s actual class.")
            else:
                st.write("The prediction differs from the example’s actual class.")


def show_test_sample(model, event: pd.DataFrame, actual_class: int) -> None:
    """Predict a single held-out event using the fitted feature order."""
    event = event.loc[:, model.feature_names_in_]
    st.table(event.T.rename(columns={event.index[0]: "Value"}))
    if st.button("Predict Event", key="predict_test_event", type="primary"):
        predicted_class = model.predict(event)[0]
        st.write(f"**Actual Class:** {CLASS_NAMES[actual_class]}")
        st.write(f"**Predicted Class:** {CLASS_NAMES[predicted_class]}")
        if predicted_class == actual_class:
            st.success("Correct prediction")
        else:
            st.error("Incorrect prediction")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(event)[0]
            st.table(pd.DataFrame({
                "Class": [CLASS_NAMES[label] for label in model.classes_],
                "Prediction Probability": [f"{value:.2%}" for value in probabilities],
            }).set_index("Class"))
            st.caption("Probabilities are shown in the fitted classifier class order.")


def evaluate_test_set(model, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Score one batch of predictions and keep the true labels out of the model inputs."""
    return classification_metrics(y_test, model.predict(x_test.loc[:, model.feature_names_in_]))


def show_test_report(evaluation: dict) -> None:
    """Show holdout metrics with an explicit class order."""
    report = evaluation["report"]
    accuracy, macro_f1 = st.columns(2)
    accuracy.metric("Test Accuracy", f"{evaluation['accuracy']:.2%}")
    macro_f1.metric("Macro F1-score", f"{report['macro avg']['f1-score']:.4f}")
    st.write(
        f"Correct predictions **{evaluation['correct']:,}** · "
        f"Incorrect predictions **{evaluation['incorrect']:,}**"
    )
    st.markdown("**Confusion Matrix**")
    st.table(confusion_table(evaluation))
    st.markdown("**Classification Report**")
    st.table(report_table(evaluation))


def show_full_test_evaluation(models: dict, test: Partition) -> None:
    """Evaluate each fitted model once per session on the same held-out partition."""
    st.subheader("Full Test Set Evaluation")
    previous = st.session_state.get("prediction_model_reports", {})
    reports = {
        name: entry for name, entry in previous.items()
        if models.get(name) is entry[0]
    }
    pending = {name: model for name, model in models.items() if name not in reports}
    st.caption("Evaluates all available models on the shared held-out split.")
    if st.button("Evaluate Full Test Set", disabled=not pending):
        try:
            for name, model in pending.items():
                reports[name] = (model, evaluate_test_set(model, *test))
        except (OSError, ValueError) as error:
            st.error(f"Could not evaluate the test set. {error}")
    st.session_state["prediction_model_reports"] = reports

    if len(reports) > 1:
        st.table(pd.DataFrame({
            name: {
                "Test Accuracy": f"{report['accuracy']:.2%}",
                "Macro Precision": f"{report['report']['macro avg']['precision']:.4f}",
                "Macro Recall": f"{report['report']['macro avg']['recall']:.4f}",
                "Macro F1-score": f"{report['report']['macro avg']['f1-score']:.4f}",
                "Correct": f"{report['correct']:,}",
                "Incorrect": f"{report['incorrect']:,}",
            }
            for name, (_, report) in reports.items()
        }))
    for name, (_, report) in reports.items():
        with st.expander(f"{name} test results", expanded=len(reports) == 1):
            show_test_report(report)


def show_test_evaluation(model, models: dict, test: Partition) -> None:
    """Use the selected model for sample predictions and both models for comparison."""
    st.header("Test Set Evaluation")
    with st.container(border=True):
        st.subheader("Random Test Sample")
        gamma, hadron = st.columns(2)
        requested_label = None
        if gamma.button("Random Gamma Sample"):
            requested_label = TARGET_ENCODING["g"]
        if hadron.button("Random Hadron Sample"):
            requested_label = TARGET_ENCODING["h"]
        if requested_label is not None:
            st.session_state.pop("prediction_test_sample", None)
            try:
                x_test, y_test = test
                event = x_test.loc[y_test.eq(requested_label)].sample(n=1)
                st.session_state["prediction_test_sample"] = (
                    event, int(y_test.at[event.index[0]])
                )
            except (OSError, ValueError) as error:
                st.error(f"Could not load a test sample. {error}")

        sample = st.session_state.get("prediction_test_sample")
        if sample is not None:
            show_test_sample(model, *sample)

    with st.container(border=True):
        show_full_test_evaluation(models, test)


def render() -> None:
    """Show manual prediction and held-out evaluation for the selected session model."""
    st.title(PREDICTION.title)
    st.write(PREDICTION.description)
    dataset = get_session_dataset()
    if dataset is None:
        return
    models = {name: result.model for name, result in get_model_results().items()}
    if not models:
        st.info("Load or train a model on the Model Training page to enable predictions.")
        st.page_link("views/model_training.py", label="Go to Model Training")
        return

    tuned_naive_bayes = {GAUSSIAN_NB_ALL_NAME, GAUSSIAN_NB_SELECTED_NAME}
    selected = st.selectbox(
        "Prediction model",
        list(models),
        format_func=lambda option: f"{option} — Tuned" if option in tuned_naive_bayes else option,
    )
    selected_model = models[selected]
    if selected in tuned_naive_bayes or hasattr(selected_model, "var_smoothing"):
        st.caption(f"Naive Bayes var_smoothing: {selected_model.get_params()['var_smoothing']}")
    show_manual_prediction(selected_model, dataset.training)
    show_test_evaluation(selected_model, models, dataset.test)


render()
