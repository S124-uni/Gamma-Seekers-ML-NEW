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
    ALL_FEATURES, NOTEBOOK_SELECTED_FEATURES, PARAMETER_GRID, GAUSSIAN_NB_ALL_NAME,
    GAUSSIAN_NB_SELECTED_NAME, tune_gaussian_nb,
    GAUSSIAN_NB_ALL_BASELINE_NAME, GAUSSIAN_NB_SELECTED_BASELINE_NAME,
    train_baseline as train_gaussian_nb,
)
from models.fold_local_nb import FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED, fold_local_model
from models.grid_training import train_grid
from models.recorded_models import recorded_model
from models.svm import train_svm
from models.xgboost_model import train_xgboost
from project_pages import MODEL_TRAINING
from utils.access import is_admin
from utils.cv_evidence import cv_evidence
from utils.model_evaluation import confusion_table, report_table
from utils.model_registry import EXPERIMENT_KEYS
from utils.model_storage import recorded_evaluation, search_export_bytes
from utils.model_storage_ui import show_experiment_storage, show_model_storage
from utils.presentation import metric_cards, page_header
from utils.session_dataset import get_session_dataset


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


def show_tuning(result: TunedResult, baseline: BaselineResult | None) -> None:
    """Display the fitted result and its available baseline comparison."""
    st.subheader("Decision Tree Hyperparameter Tuning")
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
    show_tuning_comparison(baseline, result)
    st.caption("Tuned duration includes the grid search and final refit.")
    with st.expander("Top 10 parameter combinations"):
        st.dataframe(result.top_candidates().round(6), hide_index=True)
        st.download_button("Download full Decision Tree search results", search_export_bytes(search),
                           file_name="decision_tree_cv_results.json", mime="application/json")


def show_baseline_diagnostics(result: RandomForestResult) -> None:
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


def show_forest_tuning(result: TunedRandomForestResult, baseline: RandomForestResult | None) -> None:
    """Display the fitted result and its available baseline comparison."""
    st.subheader("Random Forest Hyperparameter Tuning")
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
    show_tuning_comparison(baseline, result)
    st.caption("Tuned duration includes the grid search, refit, and training scoring.")
    with st.expander("Top 10 Random Forest parameter combinations"):
        st.dataframe(result.top_candidates().round(6), hide_index=True)
        st.download_button("Download full Random Forest search results", search_export_bytes(search),
                           file_name="random_forest_cv_results.json", mime="application/json")


def show_tuning_comparison(baseline, tuned) -> None:
    """Display all available training and cross-validation summaries."""
    runs = {"Tuned": tuned}
    if baseline is not None:
        runs = {"Baseline": baseline, **runs}
        st.markdown("**Baseline vs tuned**")
    rows = {
        "Mean CV Macro F1": ("macro_f1_mean", ".6f"),
        "Mean CV Accuracy": ("accuracy_mean", ".2%"),
        "Training accuracy": ("training_accuracy", ".2%"),
        "Training duration (s)": ("duration_seconds", ".3f"),
    }
    if isinstance(tuned, TunedRandomForestResult):
        rows["Macro F1 population SD"] = ("macro_f1_std", ".6f")
        rows["Accuracy population SD"] = ("accuracy_std", ".6f")
    st.table(pd.DataFrame({
        label: {row: format(getattr(run, field), spec) for row, (field, spec) in rows.items()}
        for label, run in runs.items()
    }))


def show_grid_result(result) -> None:
    search = result.search
    scores = pd.DataFrame(search.cv_results_)
    if search.best_params_:
        st.markdown("**Best parameters by mean CV macro F1**")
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
    st.download_button("Download full search results", search_export_bytes(search),
                       file_name="experiment_cv_results.json", mime="application/json")


TUNED_TRAINERS = {
    "Decision Tree": tune_decision_tree,
    "Random Forest": tune_random_forest,
    "SVM": train_svm,
    "XGBoost": train_xgboost,
}
NB_FEATURES = {
    "All 10 Features": (ALL_FEATURES, GAUSSIAN_NB_ALL_BASELINE_NAME, GAUSSIAN_NB_ALL_NAME),
    "Selected 7 Features": (
        NOTEBOOK_SELECTED_FEATURES, GAUSSIAN_NB_SELECTED_BASELINE_NAME, GAUSSIAN_NB_SELECTED_NAME,
    ),
}


def reset_saved_configuration() -> None:
    st.session_state.pop("saved_model_configuration", None)


def render() -> None:
    """Route the explicit training action and filter saved models by algorithm."""
    authorized = is_admin()
    page_header(MODEL_TRAINING.title, "Review verified saved models or train a separate workspace experiment."
                if authorized else "Choose an algorithm and inspect a verified saved configuration.")
    with st.container(border=True, key="gs_panel_algorithm"):
        st.subheader("Choose an algorithm")
        algorithm = st.selectbox(
            "Model", [*TUNED_TRAINERS, "Gaussian Naive Bayes"],
            on_change=reset_saved_configuration,
        )
    variant = st.radio("Training configuration", ["Baseline", "Tuned"], horizontal=True) if authorized else "Baseline"
    if algorithm == "Gaussian Naive Bayes":
        feature_set = st.selectbox("Features", list(NB_FEATURES)) if authorized else next(iter(NB_FEATURES))
        columns, baseline_name, tuned_name = NB_FEATURES[feature_set]
        if feature_set == "Selected 7 Features":
            baseline_name, tuned_name = FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED
            grid = {"nb__var_smoothing": PARAMETER_GRID["var_smoothing"]} if variant == "Tuned" else {}
            trainer = partial(train_grid, fold_local_model(), grid)
            st.caption("Fits feature selection on each training fold. The original subset remains in Saved Models.")
        else:
            trainer = partial(
                train_gaussian_nb if variant == "Baseline" else tune_gaussian_nb,
                feature_columns=columns,
            )
        configurations = {
            name: f"{label} · {kind}" + (" · Historical" if label == "Selected 7 Features" else "")
            for label, (_, baseline, tuned) in NB_FEATURES.items()
            for kind, name in (("Baseline", baseline), ("Tuned", tuned))
        } | {name: name for name in (FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED)}
    else:
        baseline_name, tuned_name = f"Baseline {algorithm}", f"Tuned {algorithm}"
        configurations = {name: name for name in (baseline_name, tuned_name)}
        st.caption("Uses all 10 dataset features.")
        if variant == "Tuned":
            trainer = TUNED_TRAINERS[algorithm]
        elif algorithm == "Decision Tree":
            trainer = train_baseline
        elif algorithm == "Random Forest":
            trainer = train_random_forest
        else:
            trainer = partial(train_grid, recorded_model(baseline_name), {})
    name = baseline_name if variant == "Baseline" else tuned_name
    result_key = EXPERIMENT_KEYS[name]
    dataset = get_session_dataset()
    if dataset is None:
        return

    if not authorized:
        st.info("Training and workspace experiments require administrator access.")
        show_model_storage(dataset, configurations, expanded=True)
        return
    if name == "Tuned Random Forest":
        st.caption("The full grid can take an hour or more on a CPU.")
    if st.button("Train Model", type="primary", icon=":material/model_training:") and authorized:
        try:
            with st.spinner(f"Cross-validating and fitting {name}…"):
                result = trainer(*dataset.training)
        except (OSError, ValueError) as error:
            st.error(f"Training could not finish. {error}")
        else:
            st.session_state[result_key] = result
            st.success(f"{name} trained as a session experiment.")

    show_model_storage(dataset, configurations)
    result = st.session_state.get(result_key)
    if result is None:
        return
    cv = cv_evidence(recorded_evaluation(result), dataset.training[1])
    st.subheader("Training-only cross-validation")
    metric_cards(
        (label, f"{cv[metric]['mean']:.4f} ± {cv[metric]['std']:.4f}", "Five validation folds")
        for metric, label in (
            ("accuracy", "Accuracy"), ("f1_macro", "Macro F1"),
            ("gamma_recall", "Gamma Recall"), ("hadron_recall", "Hadron Recall"),
        ) if metric in cv
    )
    show_experiment_storage(dataset, name, result)
    baseline = st.session_state.get(EXPERIMENT_KEYS[baseline_name])
    if name in (FOLD_LOCAL_BASELINE, FOLD_LOCAL_TUNED):
        show_grid_result(result)
    elif name == "Baseline Decision Tree":
        show_results(result)
    elif name == "Tuned Decision Tree":
        show_tuning(result, baseline)
    elif name == "Tuned Random Forest":
        show_forest_tuning(result, baseline)
    elif name == "Baseline Random Forest":
        show_baseline_diagnostics(result)
    elif algorithm == "Gaussian Naive Bayes" and variant == "Baseline":
        show_gaussian_nb_baseline(result)
    elif algorithm == "Gaussian Naive Bayes":
        st.markdown("**Best parameters by mean CV macro F1**")
        st.write(result.search.best_params_)
        st.dataframe(result.top_candidates().round(6), hide_index=True)
    else:
        show_grid_result(result)


render()
