"""Inspect verified bundles and publish distinct administrator experiments."""

import numpy as np
import pandas as pd
import streamlit as st

from utils.access import is_admin
from utils.model_evaluation import classification_metrics, confusion_table, report_table, roc_metrics
from utils.model_registry import resolve_bundle
from utils.model_storage import recorded_evaluation, save_version
from utils.presentation import metric_cards


def show_model_storage(dataset, configurations, *, expanded=False):
    """Inspect exact bundled identities without changing an experiment or approval."""
    with st.expander("Saved Models", expanded=expanded, icon=":material/inventory_2:"):
        name = st.selectbox(
            "Saved model configuration", list(configurations),
            format_func=configurations.__getitem__, key="saved_model_configuration",
        )
        selection = (dataset.fingerprint, name)
        if st.button("Load Saved Model", type="primary", icon=":material/folder_open:"):
            st.session_state["reviewed_saved_model"] = selection
        if st.session_state.get("reviewed_saved_model") != selection:
            return
        try:
            with st.spinner("Verifying the saved configuration…"):
                record = resolve_bundle(name, dataset)
        except (OSError, ValueError, EOFError) as error:
            st.error(f"Could not load {name}. {error}")
            return
        st.success(f"{name} verified for review.")
        st.caption("The selected configuration is for review. User Portal continues to use the approved artifact.")
        st.markdown("**Training CV**")
        rows = {
            label: record.cv[key] for key, label in (
                ("accuracy", "Accuracy"), ("f1_macro", "Macro F1")
            ) if key in record.cv
        }
        if rows:
            scores = pd.DataFrame.from_dict(rows, orient="index")[["mean", "std"]]
            st.table(scores.rename(columns={"mean": "Mean", "std": "Population SD"}).round(6))
        st.caption(record.cv_source)
        st.markdown("**Historical test benchmark**")
        metric_cards((
            ("Accuracy", f"{record.test['accuracy']:.4f}", "Historical test"),
            ("Macro F1", f"{record.test['report']['macro avg']['f1-score']:.4f}", "Historical test"),
            ("ROC AUC", f"{record.roc['auc']:.4f}", "Historical test"),
        ))
        with st.expander("Parameters and evaluation details"):
            st.markdown("**Recorded hyperparameters**")
            st.json(record.metadata["hyperparameters"], expanded=False)
            st.table(confusion_table(record.test))
            st.table(report_table(record.test))
        st.page_link("views/model_comparison.py", label="See ROC curves in Model Comparison")
        st.page_link("views/feature_importance.py", label="Review permutation importance")


def show_experiment_storage(dataset, name, result):
    """Evaluate an explicit session fit and save it as a new version."""
    if not is_admin():
        return
    features, target = dataset.test
    order = list(result.model.feature_names_in_)
    with st.expander("Session experiment evaluation and saving"):
        st.caption("This session fit is separate from every bundled model and public prediction.")
        cached = st.session_state.setdefault("experiment_test_reports", {})
        if st.button("Evaluate experiment on historical test data"):
            historical = features.loc[:, order]
            cached[name] = (
                result.model, classification_metrics(target, result.model.predict(historical)),
                roc_metrics(result.model, historical, target),
            )
        report = cached.get(name)
        if report is not None and report[0] is result.model:
            st.table(confusion_table(report[1]))
            st.table(report_table(report[1]))
            st.caption(f"Historical ROC AUC · {report[2]['auc']:.6f}")
        if st.button("Save Model"):
            evaluation = recorded_evaluation(result)
            evaluation["cv_source"] = "Original session experiment on five shared training folds"
            if report is not None and report[0] is result.model:
                evaluation.update(held_out=report[1], roc=report[2])
            try:
                saved = save_version(name, result.model, dataset.fingerprint, evaluation)
                sample = dataset.training[0].loc[:, order].iloc[:25]
                method = "predict_proba" if hasattr(result.model, "predict_proba") else "decision_function"
                if not (
                    np.array_equal(result.model.predict(sample), saved.model.predict(sample))
                    and np.array_equal(getattr(result.model, method)(sample), getattr(saved.model, method)(sample))
                ):
                    raise ValueError("The loaded experiment differs from the fitted model.")
            except (OSError, ValueError) as error:
                st.error(f"Could not verify the workspace save. {error}")
            else:
                st.success(f"Saved and verified {name} · Version {saved.version_id}")
                st.json({"version": saved.version_id, "sha256": saved.metadata["artifact_sha256"]}, expanded=False)
