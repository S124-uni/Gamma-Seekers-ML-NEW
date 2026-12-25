"""Read-only administrator monitoring panels."""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.admin_monitoring import approved_history, dataset_health, model_inventory, verified_model_metadata
from utils.model_evaluation import CLASS_NAMES, confusion_table, report_table
from utils.preprocessing import TARGET_ENCODING
from utils.presentation import GAMMA_COLOR, HADRON_COLOR, metric_cards
from utils.session_dataset import get_session_dataset
from views.model_comparison import show_roc_chart


def show_dashboard():
    """Display the checked dataset and authenticated approved-model diagnostics."""
    with st.spinner("Checking the dataset and model catalog…"):
        try:
            health = dataset_health()
            available = model_inventory()
        except (OSError, ValueError):
            st.error("The canonical dataset or model catalog could not be inspected.")
            return None, None
        dataset = get_session_dataset() if health.schema_valid else None
        record, history, roc = None, None, None
        if dataset is not None and dataset.fingerprint != health.fingerprint:
            st.warning("The dataset changed during inspection. Reopen the dashboard to verify the current version.")
            dataset = None
        if dataset is not None:
            try:
                record, history, roc = approved_history(dataset)
            except (OSError, ValueError, EOFError):
                st.warning("The approved artifact could not be verified.")

    with st.container(border=True, key="gs_panel_admin_summary"):
        st.subheader("System overview")
        metric_cards((
            ("Approved model", record.name if record else "Unavailable", "Current prediction configuration"),
            ("Saved model files", f"{sum(available.values())} / {len(available)}", "Bundles present on disk"),
            ("Historical evaluation", "Verified" if history is not None and roc is not None else "Incomplete",
             "Authenticated saved evidence"),
            ("Dataset schema", "Valid" if dataset is not None else "Review needed",
             f"{health.cleaned_records:,} cleaned records"),
        ))

    performance, diagnostics, models, data = st.tabs(
        ["Historical performance", "Diagnostics", "Model status", "Dataset health"]
    )
    with performance:
        show_performance(dataset, record, history, roc)
    with diagnostics:
        show_diagnostics(record, history, roc)
    with models:
        show_model_status(available, record, dataset)
    with data:
        show_dataset_health(health)
    return dataset, record


def show_performance(dataset, record, history, roc):
    st.subheader("Historical test performance")
    if history is None:
        st.info("An authenticated saved classification report is unavailable for the approved model.")
        return
    macro = history["report"]["macro avg"]
    metric_cards((
        ("Accuracy", f"{history['accuracy']:.2%}", "Correct predictions"),
        ("Macro precision", f"{macro['precision']:.2%}", "Average across Gamma and Hadron"),
        ("Macro recall", f"{macro['recall']:.2%}", "Average across Gamma and Hadron"),
        ("Macro F1", f"{macro['f1-score']:.4f}", "Average class F1 scores"),
        ("ROC AUC", f"{roc['auc']:.4f}" if roc is not None else "Unavailable", "Historical discrimination"),
    ))
    labels = dataset.test[1]
    counts = {name: int(labels.eq(code).sum()) for code, name in CLASS_NAMES.items()}
    st.caption(f"{len(labels):,} historical test events · Gamma {counts['Gamma']:,} · Hadron {counts['Hadron']:,}")
    show_class_distribution(counts, "admin-test-balance")
    st.caption("These records were evaluated previously. Training CV determined the selected model.")
    if (cv := record.cv.get("f1_macro")) is not None:
        with st.expander("Training cross-validation"):
            st.metric("Mean CV Macro F1", f"{cv['mean']:.6f}")
            st.caption(f"Population SD {cv['std']:.6f} · {record.cv_source}")


def show_diagnostics(record, history, roc):
    st.subheader("Model diagnostics")
    if history is not None:
        matrix = confusion_table(history)
        figure = px.imshow(matrix, text_auto=True, aspect="auto",
                           color_continuous_scale=["#f4efff", "#6449c9"],
                           labels={"x": "Predicted class", "y": "Actual class", "color": "Events"})
        figure.update_layout(height=310, margin={"l": 15, "r": 12, "t": 12, "b": 24})
        st.markdown("**Confusion matrix**")
        st.plotly_chart(figure, width="stretch", key="admin-confusion", config={"displaylogo": False})
        metric_cards((
            ("Correct classifications", f"{history['correct']:,}", "Actual and predicted class agree"),
            ("False positives", f"{matrix.iloc[0, 1]:,}", "Actual Gamma predicted as Hadron"),
            ("False negatives", f"{matrix.iloc[1, 0]:,}", "Actual Hadron predicted as Gamma"),
        ))
        st.caption("Hadron is positive for ROC. A Gamma-to-Hadron error misses a candidate signal. "
                   "A Hadron-to-Gamma error accepts a background event as a candidate.")
        st.caption("The authenticated report contains aggregate counts. It does not identify individual errors.")
        st.page_link("views/prediction.py", label="Inspect randomly sampled historical events")
        with st.expander("Classification report"):
            st.table(report_table(history))
    if roc is not None:
        st.markdown(f"**Historical ROC · AUC {roc['auc']:.6f}**")
        show_roc_chart({record.name: roc}, key="admin-historical-roc")
    else:
        st.info("An authenticated saved ROC curve is unavailable for the approved model.")


def show_model_status(available, record, dataset):
    st.subheader("Reviewed configurations")
    st.caption("Presence checks cover the paired model and metadata files. Verify a configuration to view its authenticated metadata.")
    table = pd.DataFrame([
        {"Configuration": name, "Variant": "Baseline" if "Baseline" in name else "Tuned",
         "Artifact": "Files present" if present else "Unavailable",
         "Approval": "Active" if record is not None and name == record.name else "—"}
        for name, present in available.items()
    ])
    st.dataframe(table, hide_index=True, width="stretch")
    options = [name for name, present in available.items() if present]
    if dataset is None or not options:
        return
    with st.expander("Verify configuration metadata"):
        name = st.selectbox("Reviewed configuration", options, index=options.index(record.name)
                            if record is not None and record.name in options else 0)
        if st.button("Verify saved artifact", icon=":material/verified:"):
            with st.spinner("Verifying model and sidecar integrity…"):
                try:
                    details = verified_model_metadata(name, dataset.fingerprint)
                except (OSError, ValueError, EOFError):
                    st.error("This model or its metadata could not be verified.")
                    return
            st.success("Saved artifact and metadata verified.")
            st.json(details, expanded=False)


def show_dataset_health(health):
    st.subheader("Dataset health")
    metric_cards((
        ("Original records", f"{health.raw_records:,}", "Canonical MAGIC CSV"),
        ("Features", health.features, "Measured variables"),
        ("Missing values", health.missing_values, "After duplicate removal"),
        ("Duplicate records", health.duplicate_records, "Exact matching rows removed by shared preprocessing"),
        ("Invalid numeric values", health.invalid_numeric_values, "Non-numeric or non-finite values"),
        ("Invalid target labels", health.invalid_labels, "Unknown non-empty labels"),
    ))
    if health.schema_valid:
        st.success("Schema and values passed the shared dataset validator.")
    else:
        st.warning("The dataset did not pass the shared validator. Model diagnostics are unavailable.")
    counts = {CLASS_NAMES[label]: health.class_counts[code] for code, label in TARGET_ENCODING.items()}
    show_class_distribution(counts, "admin-dataset-balance")
    with st.expander("Dataset verification details"):
        st.text(f"Original CSV fingerprint: {health.fingerprint}")
        st.caption(f"Class counts cover {health.cleaned_records:,} rows after duplicate removal.")


def show_class_distribution(counts, key):
    if not sum(counts.values()):
        return
    figure = px.bar(x=list(counts.values()), y=list(counts), orientation="h", color=list(counts),
                    color_discrete_map={"Gamma": GAMMA_COLOR, "Hadron": HADRON_COLOR},
                    labels={"x": "Events", "y": "Class"}, text=list(counts.values()))
    figure.update_traces(texttemplate="%{x:,}", textposition="auto")
    figure.update_layout(showlegend=False, height=177, margin={"l": 12, "r": 12, "t": 8, "b": 20},
                         yaxis_title=None)
    st.plotly_chart(figure, width="stretch", key=key, config={"displaylogo": False})
