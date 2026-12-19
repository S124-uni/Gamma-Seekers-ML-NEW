from functools import partial

import pandas as pd
import streamlit as st

from models.decision_tree import (
    BaselineResult,
    FoldResult,
    TunedResult,
    train_baseline,
    tune_decision_tree,
)
from models.random_forest import (
    RandomForestResult,
    TunedRandomForestResult,
    train_baseline as train_random_forest,
    tune_random_forest,
)
from models.naive_bayes import (
    ALL_FEATURES, NOTEBOOK_SELECTED_FEATURES, GAUSSIAN_NB_ALL_BASELINE_NAME,
    GAUSSIAN_NB_ALL_NAME, GAUSSIAN_NB_SELECTED_BASELINE_NAME,
    GAUSSIAN_NB_SELECTED_NAME, train_baseline as train_gaussian_nb_baseline,
    tune_gaussian_nb,
)
from models.grid_training import train_grid
from models.recorded_models import recorded_model
from models.svm import train_svm
from models.xgboost_model import train_xgboost
from project_pages import MODEL_TRAINING
from utils.model_evaluation import confusion_table, report_table
from utils.model_storage import search_export_bytes
from utils.model_storage_ui import show_model_storage
from utils.session_dataset import MODEL_RESULT_KEYS, Partition, get_session_dataset, use_training_result


CLASS_NAMES = ("Gamma (0)", "Hadron (1)")


def show_fold(fold: FoldResult) -> None:
    """Display observed counts and derive the validation metrics for one fold."""
    st.write(
        f"Training records **{fold.training_records:,}** · "
        f"Validation records **{fold.validation_records:,}** · "
        f"Correct predictions **{fold.correct:,}** · Incorrect predictions **{fold.incorrect:,}**"
    )
    st.markdown("**Validation confusion matrix**")
    st.table(pd.DataFrame(
        fold.confusion,
        index=[f"Actual {name}" for name in CLASS_NAMES],
        columns=[f"Predicted {name}" for name in CLASS_NAMES],
    ))
    classes = (fold.gamma, fold.hadron)
    st.table(pd.DataFrame({
        "Actual records": [scores.tp + scores.fn for scores in classes],
        "Predicted records": [scores.tp + scores.fp for scores in classes],
        "Precision": [f"{scores.precision:.6f}" for scores in classes],
        "Recall": [f"{scores.recall:.6f}" for scores in classes],
        "F1-score": [f"{scores.f1:.6f}" for scores in classes],
    }, index=CLASS_NAMES))

    st.latex(
        rf"\mathrm{{Accuracy}}=\frac{{\mathrm{{correct}}}}{{\mathrm{{validation\ records}}}}"
        rf"=\frac{{{fold.gamma.tp}+{fold.hadron.tp}}}{{{fold.validation_records}}}"
        rf"\approx {fold.accuracy:.6f}"
    )
    st.caption("TP, FP, and FN are true positives, false positives, and false negatives for the named class.")
    for name, scores in zip(CLASS_NAMES, classes):
        st.markdown(f"**{name} calculations**")
        tp, fp, fn = scores.tp, scores.fp, scores.fn
        st.latex(
            rf"\begin{{aligned}}"
            rf"\mathrm{{Precision}} &= \frac{{TP}}{{TP+FP}}"
            rf"=\frac{{{tp}}}{{{tp}+{fp}}}\approx {scores.precision:.6f} \\"
            rf"\mathrm{{Recall}} &= \frac{{TP}}{{TP+FN}}"
            rf"=\frac{{{tp}}}{{{tp}+{fn}}}\approx {scores.recall:.6f} \\"
            rf"F_1 &= \frac{{2TP}}{{2TP+FP+FN}}"
            rf"=\frac{{2\cdot {tp}}}{{2\cdot {tp}+{fp}+{fn}}}\approx {scores.f1:.6f}"
            rf"\end{{aligned}}"
        )
    st.latex(
        rf"\mathrm{{Macro\ F_1}}=\frac{{F_{{1,\mathrm{{Gamma}}}}+F_{{1,\mathrm{{Hadron}}}}}}{{2}}"
        rf"\approx\frac{{{fold.gamma.f1:.6f}+{fold.hadron.f1:.6f}}}{{2}}"
        rf"\approx {fold.macro_f1:.6f}"
    )


def show_aggregate(metric: str, scores: list[float], average: float, deviation: float) -> None:
    """Show the mean and population standard deviation using the displayed fold scores."""
    st.markdown(f"**{metric}**")
    terms = " + ".join(f"{score:.6f}" for score in scores)
    squared_terms = " + ".join(f"({score:.6f}-{average:.6f})^2" for score in scores)
    st.latex(rf"\bar{{x}}=\frac{{\sum_{{i=1}}^{{n}}x_i}}{{n}}"
             rf"\approx\frac{{{terms}}}{{{len(scores)}}}\approx {average:.6f}")
    st.latex(
        rf"\begin{{aligned}}"
        rf"\sigma &= \sqrt{{\frac{{\sum_{{i=1}}^{{n}}(x_i-\bar{{x}})^2}}{{n}}}}"
        rf"\quad (\mathrm{{ddof}}=0) \\"
        rf"&\approx \sqrt{{\frac{{{squared_terms}}}{{{len(scores)}}}}}"
        rf"\approx {deviation:.6f}"
        rf"\end{{aligned}}"
    )


def show_details(result: BaselineResult) -> None:
    """Show checked fold results and expandable worked calculations."""
    st.subheader("Detailed Calculations")
    st.caption(
        "Manual fold metrics and full training accuracy matched scikit-learn on the same predictions. "
        "Substitutions are rounded for display. Metrics with a zero denominator use a score of zero."
    )
    st.table(pd.DataFrame([
        {
            "Fold": number,
            "Training records": fold.training_records,
            "Validation records": fold.validation_records,
            "Correct": fold.correct,
            "Incorrect": fold.incorrect,
            "Accuracy": f"{fold.accuracy:.6f}",
            "Macro F1-score": f"{fold.macro_f1:.6f}",
        }
        for number, fold in enumerate(result.folds, start=1)
    ]).set_index("Fold"))

    for number, fold in enumerate(result.folds, start=1):
        with st.expander(f"Fold {number} calculations"):
            show_fold(fold)

    with st.expander("Cross-validation and training summary calculations"):
        show_aggregate("CV accuracy", [f.accuracy for f in result.folds],
                       result.accuracy_mean, result.accuracy_std)
        show_aggregate("CV macro F1-score", [f.macro_f1 for f in result.folds],
                       result.macro_f1_mean, result.macro_f1_std)
        st.latex(
            rf"\mathrm{{Training\ accuracy}}=\frac{{\mathrm{{correct\ training\ predictions}}}}"
            rf"{{\mathrm{{training\ records}}}}=\frac{{{result.training_correct}}}"
            rf"{{{result.training_records}}}\approx {result.training_accuracy:.6f}"
        )
        st.latex(
            rf"\mathrm{{Overfitting\ gap}}=\mathrm{{Training\ accuracy}}-\mathrm{{Mean\ CV\ accuracy}}"
            rf"\approx {result.training_accuracy:.6f}-{result.accuracy_mean:.6f}"
            rf"\approx {result.overfitting_gap:.6f}"
        )
        st.write(f"Overfitting gap **{result.overfitting_gap * 100:.2f} percentage points**")


def show_results(result: BaselineResult) -> None:
    """Display the latest scores and flag a substantial training accuracy gap."""
    st.subheader("Stratified 5-fold cross-validation")
    accuracy, macro_f1 = st.columns(2)
    accuracy.metric("Mean CV accuracy", f"{result.accuracy_mean:.2%}")
    accuracy.caption(f"Standard deviation {result.accuracy_std * 100:.2f} percentage points")
    macro_f1.metric("Mean CV macro F1-score", f"{result.macro_f1_mean:.2%}")
    macro_f1.caption(f"Standard deviation {result.macro_f1_std * 100:.2f} percentage points")

    training, duration = st.columns(2)
    training.metric("Training accuracy", f"{result.training_accuracy:.2%}")
    duration.metric("Training duration", f"{result.duration_seconds:.3f} s")
    duration.caption("Includes cross-validation, the full training fit, and training scoring.")

    accuracy_gap = result.overfitting_gap
    if accuracy_gap >= 0.05:
        st.warning(
            f"Possible overfitting. Training accuracy is {accuracy_gap * 100:.2f} "
            "percentage points above mean cross-validation accuracy."
        )
    st.page_link("views/prediction.py", label="Go to Prediction")
    show_details(result)


def show_tuning(baseline: BaselineResult, training: Partition) -> None:
    """Run the training-only search and compare it with the session's baseline."""
    st.subheader("Decision Tree Hyperparameter Tuning")
    if st.button("Tune Decision Tree"):
        try:
            with st.spinner("Searching hyperparameters on the training partition…"):
                tuned = tune_decision_tree(*training)
        except (OSError, ValueError) as error:
            st.error(f"Tuning could not finish. {error}")
        else:
            st.session_state["tuned_decision_tree_result"] = tuned
            use_training_result("tuned_decision_tree_result")
            st.success("Tuned Decision Tree is available on the Prediction page.")

    result: TunedResult | None = st.session_state.get("tuned_decision_tree_result")
    if result is None:
        return

    search = result.search
    candidates = len(search.cv_results_["params"])
    st.caption(
        f"{candidates} combinations · {search.n_splits_} folds · "
        f"{candidates * search.n_splits_} CV fits plus one refit"
    )
    st.markdown("**Best hyperparameters by mean CV Macro F1**")
    st.table(pd.DataFrame(
        {"Value": [str(value) for value in search.best_params_.values()]},
        index=list(search.best_params_),
    ))
    st.markdown("**Baseline vs tuned**")
    st.table(pd.DataFrame(
        {
            label: [f"{run.macro_f1_mean:.4f}", f"{run.accuracy_mean:.2%}",
                    f"{run.training_accuracy:.2%}", f"{run.duration_seconds:.3f} s"]
            for label, run in (("Baseline", baseline), ("Tuned", result))
        },
        index=["Mean CV Macro F1", "Mean CV Accuracy", "Training accuracy", "Training duration"],
    ))
    st.caption("Tuned duration includes the grid search and final refit.")
    with st.expander("Top 10 parameter combinations"):
        st.dataframe(result.top_candidates().round(6), hide_index=True)
        st.download_button("Download full Decision Tree search results", search_export_bytes(search),
                           file_name="decision_tree_cv_results.json", mime="application/json")


def show_random_forest(result: RandomForestResult) -> None:
    """Display fold scores and pooled out-of-fold diagnostics."""
    st.subheader("Stratified 5-fold cross-validation")
    accuracy, f1 = st.columns(2)
    accuracy.metric("Mean CV accuracy", f"{result.accuracy_mean:.2%}")
    accuracy.caption(f"Population SD {result.accuracy_std:.4f}")
    f1.metric("Mean CV macro F1-score", f"{result.macro_f1_mean:.4f}")
    f1.caption(f"Population SD {result.macro_f1_std:.4f}")
    training, duration = st.columns(2)
    training.metric("Training accuracy", f"{result.training_accuracy:.2%}")
    duration.metric("Training duration", f"{result.duration_seconds:.3f} s")
    with st.expander("Fold scores and out-of-fold classification report"):
        st.table(pd.DataFrame(
            [(fold.accuracy, fold.macro_f1) for fold in result.folds],
            index=pd.RangeIndex(1, len(result.folds) + 1, name="Fold"),
            columns=["Accuracy", "Macro F1"],
        ).round(6))
        st.caption("The matrix and report pool one validation prediction per training record.")
        st.markdown("**Confusion Matrix**")
        st.table(confusion_table(result.validation_metrics))
        st.markdown("**Classification Report**")
        st.table(report_table(result.validation_metrics))
    st.page_link("views/prediction.py", label="Go to Prediction")
    st.page_link("views/model_comparison.py", label="Go to Model Comparison")


def show_gaussian_nb_baseline(result) -> None:
    """Display the cross-validation summary for a Gaussian NB baseline."""
    st.subheader("Stratified 5-fold cross-validation")
    accuracy, macro_f1 = st.columns(2)
    accuracy.metric("Mean CV accuracy", f"{result.accuracy_mean:.2%}")
    accuracy.caption(f"Population SD {result.accuracy_std:.4f}")
    macro_f1.metric("Mean CV macro F1-score", f"{result.macro_f1_mean:.4f}")
    macro_f1.caption(f"Population SD {result.macro_f1_std:.4f}")
    training, duration = st.columns(2)
    training.metric("Training accuracy", f"{result.training_accuracy:.2%}")
    duration.metric("Training duration", f"{result.duration_seconds:.3f} s")
    st.page_link("views/prediction.py", label="Go to Prediction")
    st.page_link("views/model_comparison.py", label="Go to Model Comparison")


def show_forest_tuning(baseline: RandomForestResult, training: Partition) -> None:
    """Add a tuned forest while retaining the existing baseline and its diagnostics."""
    st.subheader("Random Forest Hyperparameter Tuning")
    st.caption("The full grid can take an hour or more on a CPU.")
    if st.button("Tune Random Forest"):
        try:
            with st.spinner("Searching Random Forest hyperparameters on training folds…"):
                tuned = tune_random_forest(*training)
        except (OSError, ValueError) as error:
            st.error(f"Tuning could not finish. {error}")
        else:
            st.session_state["tuned_random_forest_result"] = tuned
            use_training_result("tuned_random_forest_result")
            st.success("Tuned Random Forest is available on the Prediction page.")

    result: TunedRandomForestResult | None = st.session_state.get("tuned_random_forest_result")
    if result is None:
        return

    search = result.search
    candidates = len(search.cv_results_["params"])
    st.caption(
        f"{candidates} combinations · {search.n_splits_} folds · "
        f"{candidates * search.n_splits_} CV fits plus one refit"
    )
    st.markdown("**Best hyperparameters by mean CV Macro F1**")
    st.table(pd.DataFrame(
        {"Value": [str(value) for value in search.best_params_.values()]},
        index=list(search.best_params_),
    ))
    st.markdown("**Baseline vs tuned Random Forest**")
    st.table(pd.DataFrame({
        label: {
            "Mean CV Macro F1": f"{run.macro_f1_mean:.6f}",
            "Macro F1 population SD": f"{run.macro_f1_std:.6f}",
            "Mean CV Accuracy": f"{run.accuracy_mean:.2%}",
            "Accuracy population SD (percentage points)": f"{run.accuracy_std * 100:.4f}",
            "Training accuracy": f"{run.training_accuracy:.2%}",
            "Training duration": f"{run.duration_seconds:.2f} s",
        }
        for label, run in (("Baseline", baseline), ("Tuned", result))
    }))
    st.caption("Tuned duration includes the grid search, refit, and training scoring.")
    with st.expander("Top 10 Random Forest parameter combinations"):
        st.dataframe(result.top_candidates().round(6), hide_index=True)
        st.download_button("Download full Random Forest search results", search_export_bytes(search),
                           file_name="random_forest_cv_results.json", mime="application/json")


def show_grid_result(result) -> None:
    search = result.search
    scores = pd.DataFrame(search.cv_results_)
    if search.best_params_:
        st.markdown("**Best parameters by mean CV Hadron F1**")
        st.write(search.best_params_)
    st.caption("Five folds on training data. Macro F1 averages Gamma and Hadron equally.")
    st.dataframe(pd.DataFrame({
        "Parameters": scores["params"].map(lambda params: str(params) if params else "Fixed baseline"),
        "Mean CV accuracy": scores["mean_test_accuracy"],
        "Accuracy SD": scores["std_test_accuracy"],
        "Mean Hadron F1": scores["mean_test_f1"],
        "Hadron F1 SD": scores["std_test_f1"],
        "Mean macro F1": scores["mean_test_f1_macro"],
        "Macro F1 SD": scores["std_test_f1_macro"],
    }).round(6), hide_index=True)
    st.caption("Use Saved Models to save this result for a future session.")


def render() -> None:
    """Train the selected baseline on demand and retain the result in this session."""
    st.title(MODEL_TRAINING.title)
    st.write(MODEL_TRAINING.description)
    trainers = {
        "Decision Tree": (train_baseline, "decision_tree_result"),
        "Random Forest": (train_random_forest, "random_forest_result"),
        "All 10 Features — Baseline": (
            partial(train_gaussian_nb_baseline, feature_columns=ALL_FEATURES),
            MODEL_RESULT_KEYS[GAUSSIAN_NB_ALL_BASELINE_NAME],
        ),
        "All 10 Features — Tuned": (
            partial(tune_gaussian_nb, feature_columns=ALL_FEATURES), MODEL_RESULT_KEYS[GAUSSIAN_NB_ALL_NAME],
        ),
        "Selected 7 Features — Baseline": (
            partial(train_gaussian_nb_baseline, feature_columns=NOTEBOOK_SELECTED_FEATURES),
            MODEL_RESULT_KEYS[GAUSSIAN_NB_SELECTED_BASELINE_NAME],
        ),
        "Selected 7 Features — Tuned": (
            partial(tune_gaussian_nb, feature_columns=NOTEBOOK_SELECTED_FEATURES),
            MODEL_RESULT_KEYS[GAUSSIAN_NB_SELECTED_NAME],
        ),
        "SVM": (train_svm, MODEL_RESULT_KEYS["Tuned SVM"]),
        "XGBoost": (train_xgboost, MODEL_RESULT_KEYS["Tuned XGBoost"]),
    }
    selected = st.selectbox("Model", list(trainers))
    dataset = get_session_dataset()
    if dataset is None:
        return
    show_model_storage(dataset)

    trainer, result_key = trainers[selected]
    if selected in ("SVM", "XGBoost"):
        variant = st.radio("Configuration", ["Tuned", "Baseline"], horizontal=True)
        name = f"{variant} {selected}"
        result_key = MODEL_RESULT_KEYS[name]
        if variant == "Baseline":
            trainer = partial(train_grid, recorded_model(name), {})
        st.caption(f"To reuse {name} without training, select it in Saved Models.")
    if st.button("Train Model", type="primary"):
        try:
            with st.spinner(f"Cross-validating and fitting the {selected}…"):
                result = trainer(*dataset.training)
        except (OSError, ValueError) as error:
            st.error(f"Training could not finish. {error}")
        else:
            st.session_state[result_key] = result
            use_training_result(result_key)
            st.success(f"{selected} trained and ready for prediction.")

    loaded = st.session_state.get("loaded_model_results", {})
    if any(MODEL_RESULT_KEYS[n] == result_key for n in loaded):
        return
    result = st.session_state.get(result_key)
    if result is not None:
        if selected == "Decision Tree":
            show_tuning(result, dataset.training)
            show_results(result)
        elif selected == "Random Forest":
            show_random_forest(result)
            show_forest_tuning(result, dataset.training)
        elif selected in ("All 10 Features — Baseline", "Selected 7 Features — Baseline"):
            show_gaussian_nb_baseline(result)
        elif selected in ("All 10 Features — Tuned", "Selected 7 Features — Tuned"):
            st.markdown("**Best parameters by mean CV macro F1**")
            st.write(result.search.best_params_)
            st.dataframe(result.top_candidates().round(6), hide_index=True)
        else:
            show_grid_result(result)


render()
