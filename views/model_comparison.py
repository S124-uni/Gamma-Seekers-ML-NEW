"""Compare shared training CV and historical test results for verified models."""

import json

import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative
import streamlit as st

from project_pages import MODEL_COMPARISON
from utils.model_evaluation import confusion_table, report_table
from utils.model_registry import (
    EVIDENCE_PATH, compare_bundles, select_best, show_approved_model,
)
from utils.presentation import metric_cards, page_header
from utils.session_dataset import get_session_dataset


def mean_sd(metric):
    return f"{metric['mean']:.4f} ± {metric['std']:.4f}" if metric else "Unavailable"


def show_comparison(records, best):
    names = sorted(records, key=lambda name: (
        not records[name].eligible, -records[name].cv.get("f1_macro", {}).get("mean", -1), name,
    ))
    rows = {}
    for name in names:
        row = records[name]
        rows[name] = {
            "Configuration": f"{row.configuration} · {row.feature_set}",
            "CV Accuracy mean ± SD": mean_sd(row.cv.get("accuracy")),
            "CV Macro F1 mean ± SD": mean_sd(row.cv.get("f1_macro")),
            "CV Gamma Recall mean ± SD": mean_sd(row.cv.get("gamma_recall")),
            "Historical Test Accuracy": round(row.test["accuracy"], 6),
            "Historical Test Macro F1": round(row.test["report"]["macro avg"]["f1-score"], 6),
            "Historical Test ROC AUC": round(row.roc["auc"], 6),
        }
    if best:
        with st.container(border=True, key="gs_panel_best"):
            st.success(f"Best by training CV: {best.name} · Mean macro F1 {best.cv['f1_macro']['mean']:.4f}",
                       icon=":material/emoji_events:")
            alternatives = sorted(
                (row for row in records.values() if row is not best and row.eligible
                 and {"f1_macro", "accuracy"} <= row.cv.keys()),
                key=lambda row: (-row.cv["f1_macro"]["mean"], -row.cv["accuracy"]["mean"], row.name),
            )
            metric_cards(
                (row.name, mean_sd(row.cv["f1_macro"]),
                 "CV winner · Macro F1" if row is best else "Training CV · Macro F1")
                for row in (best, *alternatives[:2])
            )
    with st.container(border=True, key="gs_panel_comparison"):
        st.subheader("Compare performance")
        show_metric_chart(records, best)

    with st.expander("Full comparison table"):
        mean_sd_help = "Five validation-fold scores. Arithmetic mean ± population standard deviation."
        st.dataframe(
            pd.DataFrame.from_dict(rows, orient="index").rename_axis("Model"),
            height=440,
            row_height=32,
            column_config={
                "_index": st.column_config.TextColumn("Model", width=178),
                "Configuration": st.column_config.TextColumn(width=148),
                "CV Accuracy mean ± SD": st.column_config.TextColumn("CV Accuracy", width=123, help=mean_sd_help),
                "CV Macro F1 mean ± SD": st.column_config.TextColumn("CV Macro F1", width=123, help=mean_sd_help),
                "CV Gamma Recall mean ± SD": st.column_config.TextColumn("CV Gamma Recall", width=124, help=mean_sd_help),
                "Historical Test Accuracy": st.column_config.NumberColumn("Historical Acc.", width=100, format="%.4f"),
                "Historical Test Macro F1": st.column_config.NumberColumn("Historical F1", width=99, format="%.4f",
                                                                         help="Historical test macro F1"),
                "Historical Test ROC AUC": st.column_config.NumberColumn("Historical AUC", width=100, format="%.4f"),
            },
        )
        st.caption("The test partition has been evaluated before. The ranking uses comparable training CV. "
                   "Historical preselected subsets and nested fold-local NB benchmarks are excluded from that ranking.")
    with st.expander("Configuration details"):
        name = st.selectbox("Report configuration", names)
        row = records[name]
        st.write(f"**CV evidence** · {row.cv_source}")
        st.write(f"**Historical test evidence** · {row.test_source}")
        st.write(f"**CV Hadron Recall** · {mean_sd(row.cv.get('hadron_recall'))}")
        st.table(confusion_table(row.test))
        st.table(report_table(row.test))
        st.json(row.reference() | {"hyperparameters": row.metadata["hyperparameters"],
                                   "feature_order": row.metadata["feature_order"]}, expanded=False)
        show_roc_chart({name: row.roc}, key="individual-roc")


def show_metric_chart(records, best):
    """Show available recorded metrics for the selected model families."""
    metrics = {
        "Training CV Macro F1": lambda row: row.cv.get("f1_macro", {}).get("mean"),
        "Training CV Accuracy": lambda row: row.cv.get("accuracy", {}).get("mean"),
        "Training CV Gamma Recall": lambda row: row.cv.get("gamma_recall", {}).get("mean"),
        "Historical Test Accuracy": lambda row: row.test["accuracy"],
        "Historical Test Macro F1": lambda row: row.test["report"]["macro avg"]["f1-score"],
        "Historical Test ROC AUC": lambda row: row.roc["auc"],
    }
    measure, family = st.columns(2)
    metric = measure.selectbox("Metric", list(metrics),
                               help="Macro F1 gives the two classes equal weight.")
    algorithms = list(dict.fromkeys(row.algorithm for row in records.values()))
    selected = family.selectbox("Model family", ["All families", *algorithms])
    rows = []
    for row in records.values():
        if selected != "All families" and row.algorithm != selected:
            continue
        value = metrics[metric](row)
        if value is not None:
            status = "CV winner" if row is best else "Comparable CV" if row.eligible else "Separate NB benchmark"
            rows.append({"Model": row.name, "Score": value, "Evidence": status})
    if not rows:
        st.info("This metric is unavailable for the selected family.")
        return
    st.vega_lite_chart(pd.DataFrame(rows), {
        "height": max(150, 25 * len(rows)),
        "mark": {"type": "bar", "cornerRadiusEnd": 4},
        "encoding": {
            "x": {"field": "Score", "type": "quantitative", "title": metric,
                  "scale": {"domain": [0, 1]}, "axis": {"format": ".0%"}},
            "y": {"field": "Model", "type": "nominal", "sort": "-x", "title": None,
                  "axis": {"labelLimit": 155}},
            "color": {"field": "Evidence", "type": "nominal",
                      "scale": {"domain": ["CV winner", "Comparable CV", "Separate NB benchmark"],
                                "range": ["#6449c9", "#7089bd", "#a9acb9"]}, "legend": None},
            "tooltip": [{"field": "Model"}, {"field": "Score", "type": "quantitative", "format": ".6f"},
                        {"field": "Evidence"}],
        },
    }, width="stretch")
    st.caption("The highlighted model is the training-CV winner. Historical scores are a separate benchmark.")


def roc_figure(curves):
    """Use one independently ordered trace for each recorded historical ROC."""
    figure = go.Figure()
    for index, (name, curve) in enumerate(curves.items()):
        figure.add_scatter(
            x=curve["fpr"], y=curve["tpr"], mode="lines",
            name=f"{name} · AUC {curve['auc']:.4f}",
            line={"color": qualitative.Dark24[index % len(qualitative.Dark24)], "width": 2.5},
            hovertemplate="%{fullData.name}<br>FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>",
        )
    figure.add_scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random classifier",
        line={"color": "#76697A", "dash": "dash", "width": 1.5},
        hoverinfo="skip",
    )
    figure.update_layout(
        xaxis={"range": [0, 1], "title": "False-positive rate · Gamma classified as Hadron"},
        yaxis={"range": [0, 1], "title": "True-positive rate · Hadron recall"},
        hovermode="closest", height=423,
        legend={"orientation": "h", "yanchor": "top", "y": -0.22},
        margin={"l": 35, "r": 15, "t": 15, "b": 135},
    )
    return figure


def show_roc_chart(curves, *, key):
    st.plotly_chart(roc_figure(curves), width="stretch", key=key, config={"displaylogo": False})


def show_combined_roc(records):
    with st.expander("Combined historical ROC curves"):
        st.caption("Hadron (1) is the positive class. SVM uses decision scores. "
                   "Matching curves can overlap, so use the selector to inspect them individually.")
        names = st.multiselect("ROC configurations", list(records), default=list(records))
        if names:
            show_roc_chart({name: records[name].roc for name in names}, key="combined-roc")
        else:
            st.info("Select at least one configuration to display its ROC curve.")


def show_nb_study(dataset):
    if not EVIDENCE_PATH.is_file():
        return
    evidence = json.loads(EVIDENCE_PATH.read_bytes())
    if evidence.get("dataset_fingerprint") != dataset.fingerprint:
        return
    with st.expander("Gaussian Naive Bayes · fold-local feature study"):
        st.caption("Five shared outer folds. Tuning chooses smoothing by macro F1 inside each outer training partition.")
        st.dataframe(pd.DataFrame.from_dict({
            name: {label: mean_sd(record["cv_metrics"][metric]) for metric, label in (
                ("accuracy", "CV Accuracy"), ("f1_macro", "CV Macro F1"),
                ("gamma_recall", "CV Gamma Recall"), ("hadron_recall", "CV Hadron Recall"),
            )}
            for name, record in evidence["nested_nb_cv"].items()
        }, orient="index"))
        st.caption("The two reviewed fold-local model reports are in the main comparison above.")


def render():
    page_header(MODEL_COMPARISON.title, "Compare the reviewed classifiers using training scores and historical test results.")
    dataset = get_session_dataset()
    if dataset is None:
        return
    records, errors = compare_bundles(dataset)
    for name, error in errors.items():
        st.warning(f"{name} unavailable. {error}")
    if not records:
        return
    if errors:
        st.warning("Some configurations could not be verified. The CV ranking is incomplete.")
    approved = show_approved_model(dataset)
    if approved is not None:
        st.caption(f"Approved for public prediction · {approved.name} · {approved.version}")
    show_comparison(records, select_best(records) if not errors else None)
    with st.expander("How the winner is chosen"):
        st.write("We rank comparable models by mean training-CV Macro F1. It gives Gamma and Hadron equal weight. "
                 "CV accuracy and then model name break exact ties. Historical test scores do not determine the winner.")
        if (best := select_best(records)) and not errors:
            st.caption(f"Winner CV Gamma Recall {mean_sd(best.cv.get('gamma_recall'))} · "
                       f"CV Hadron Recall {mean_sd(best.cv.get('hadron_recall'))}.")
    show_combined_roc(records)
    show_nb_study(dataset)


if __name__ == "__main__":
    render()
