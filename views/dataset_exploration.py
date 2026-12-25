from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from project_pages import DATASET_EXPLORATION, FEATURE_DESCRIPTIONS
from utils.preprocessing import DATA_PATH, FEATURE_COLUMNS, separate_features_target
from utils.presentation import FEATURE_LABELS, GAMMA_COLOR, HADRON_COLOR, metric_cards, page_header
from utils.session_dataset import get_session_dataset


CLASS_NAMES = {0: "Gamma", 1: "Hadron"}
CLASS_COLORS = {"Gamma": GAMMA_COLOR, "Hadron": HADRON_COLOR}


@st.cache_data(show_spinner=False)
def _load_eda_assets(
    original_path: str,
    cleaned_path: str,
    original_file_version: int,
    cleaned_file_version: int,
) -> tuple[int, pd.DataFrame, pd.DataFrame, dict, dict]:
    """Load EDA data and prepare compact chart inputs, cached by source file versions."""
    # These version arguments are cache keys so edits to either CSV invalidate the result.
    del original_file_version, cleaned_file_version
    original_record_count = len(pd.read_csv(original_path))
    data = pd.read_csv(cleaned_path)
    # The pre-cleaned CSV stores the target as 0/1; the shared validator expects g/h.
    data["class"] = data["class"].map({0: "g", 1: "h"})
    features, target = separate_features_target(data)

    class_values = target.map(CLASS_NAMES).to_numpy()
    eda_data = features.copy()
    eda_data["Class"] = class_values
    class_masks = {name: class_values == name for name in CLASS_COLORS}

    histogram_data = {}
    boxplot_data = {}
    for feature in FEATURE_COLUMNS:
        values = features[feature].to_numpy()
        edges = np.histogram_bin_edges(values, bins="auto")
        histogram_data[feature] = {
            "centers": ((edges[:-1] + edges[1:]) / 2).tolist(),
            "widths": np.diff(edges).tolist(),
            "counts": {
                name: np.histogram(values[class_masks[name]], bins=edges)[0].tolist()
                for name in CLASS_COLORS
            },
        }

        feature_boxplots = {}
        for name, mask in class_masks.items():
            class_feature_values = values[mask]
            q1, median, q3 = np.quantile(
                class_feature_values, [0.25, 0.5, 0.75], method="linear"
            )
            iqr = q3 - q1
            lower_limit = q1 - 1.5 * iqr
            upper_limit = q3 + 1.5 * iqr
            inlier_values = class_feature_values[
                (class_feature_values >= lower_limit) & (class_feature_values <= upper_limit)
            ]
            outliers = class_feature_values[
                (class_feature_values < lower_limit) | (class_feature_values > upper_limit)
            ]
            feature_boxplots[name] = {
                "q1": float(q1),
                "median": float(median),
                "q3": float(q3),
                "lowerfence": float(inlier_values.min()),
                "upperfence": float(inlier_values.max()),
                "outliers": outliers.tolist(),
            }
        boxplot_data[feature] = feature_boxplots

    return original_record_count, features, eda_data, histogram_data, boxplot_data


def _render_feature_histogram(histogram: dict, feature: str, selected_class: str, *, scope="selected") -> None:
    figure = go.Figure()
    visible_classes = CLASS_COLORS if selected_class == "Both classes" else (selected_class,)
    for class_name in visible_classes:
        figure.add_trace(
            go.Bar(
                x=histogram["centers"],
                y=histogram["counts"][class_name],
                name=class_name,
                marker_color=CLASS_COLORS[class_name],
                opacity=0.72,
                hovertemplate=f"{feature}: %{{x}}<br>Events: %{{y}}<extra>{class_name}</extra>",
            )
        )
    figure.update_layout(
        title=feature,
        xaxis_title=feature,
        yaxis_title="Number of events",
        height=300,
        margin={"l": 12, "r": 12, "t": 39, "b": 38},
        legend={"orientation": "h", "y": 1.15},
        barmode="group",
    )
    st.plotly_chart(figure, width="stretch", key=f"eda-{scope}-{feature}-histogram", config={"displaylogo": False})


def _render_feature_boxplot(boxplot: dict, feature: str, *, scope="selected") -> None:
    figure = go.Figure()
    for class_name, statistics in boxplot[feature].items():
        outliers = statistics["outliers"]
        trace_options = {
            "q1": [statistics["q1"]],
            "median": [statistics["median"]],
            "q3": [statistics["q3"]],
            "lowerfence": [statistics["lowerfence"]],
            "upperfence": [statistics["upperfence"]],
            "boxpoints": "outliers" if outliers else False,
        }
        if outliers:
            trace_options["y"] = [outliers]

        figure.add_trace(
            go.Box(
                x=[class_name],
                name=class_name,
                marker_color=CLASS_COLORS[class_name],
                line_color=CLASS_COLORS[class_name],
                quartilemethod="linear",
                hovertemplate=f"{class_name}<br>{feature}: %{{y}}<extra></extra>",
                **trace_options,
            )
        )
    figure.update_layout(
        title=feature,
        xaxis_title="Class",
        yaxis_title=f"{feature} value",
        legend_title="Class",
    )
    st.plotly_chart(figure, width="stretch", key=f"eda-{scope}-{feature}-boxplot", config={"displaylogo": False})


def render() -> None:
    page_header(DATASET_EXPLORATION.title, "Explore how telescope measurements differ across Gamma and Hadron events.")
    with st.container(border=True, key="gs_panel_source"):
        st.subheader("Dataset source")
        selection = st.selectbox("Dataset", ("MAGIC Gamma Telescope",), index=None,
                                 placeholder="Select the supported dataset")
        st.caption("19,020 source events · 10 numeric features · Gamma (0) or Hadron (1)")
        st.markdown("[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/159/magic%2Bgamma%2Btelescope)")
        if st.button("Load dataset", disabled=selection is None, type="primary",
                     icon=":material/database:") and selection:
            st.session_state["eda_dataset_selection"] = selection
    if selection is None or st.session_state.get("eda_dataset_selection") != selection:
        st.info("Select the MAGIC dataset and load it to see its class balance and charts.")
        return

    with st.spinner("Checking the dataset and shared split…"):
        dataset = get_session_dataset()
    if dataset is None:
        return
    try:
        original_path = DATA_PATH
        cleaned_path = original_path.parent / "telescope_data_cleaned.csv"
        source_count, features, eda_data, histogram_data, boxplot_data = _load_eda_assets(
            str(original_path), str(cleaned_path), original_path.stat().st_mtime_ns, cleaned_path.stat().st_mtime_ns,
        )
    except (OSError, ValueError) as error:
        st.error(f"Could not load or prepare the dataset: {error}")
        return

    st.success(f"{selection} loaded. Shared split validated.", icon=":material/task_alt:")
    metric_cards((
        ("Source events", f"{source_count:,}", "Before duplicate removal"),
        ("Cleaned events", f"{len(eda_data):,}", "Used in the charts below"),
        ("Duplicates removed", f"{source_count - len(eda_data):,}", "Exact matching rows"),
        ("Features", len(FEATURE_COLUMNS), "Numerical measurements"),
    ))
    counts = eda_data["Class"].value_counts().reindex(["Gamma", "Hadron"], fill_value=0)
    with st.container(border=True, key="gs_panel_balance"):
        st.subheader("Class distribution")
        chart, labels = st.columns([1.35, 1], gap="medium")
        with chart:
            balance = px.pie(names=counts.index, values=counts.to_numpy(), hole=.63,
                             color=counts.index, color_discrete_map=CLASS_COLORS)
            balance.update_traces(sort=False, textinfo="percent",
                                  hovertemplate="%{label}<br>%{value:,} events<extra></extra>")
            balance.update_layout(showlegend=False, height=239, margin={"l": 8, "r": 8, "t": 8, "b": 8})
            st.plotly_chart(balance, width="stretch", config={"displaylogo": False})
        with labels:
            for label, count in counts.items():
                st.markdown(f"**{label}**")
                st.caption(f"{count:,} events · {count / counts.sum():.1%}")
            st.caption("Gamma is the candidate signal. Hadron is the background class.")

    with st.container(border=True, key="gs_panel_measurements"):
        st.subheader("Explore measurements")
        feature_picker, class_picker = st.columns(2)
        feature = feature_picker.selectbox("Measurement", FEATURE_COLUMNS,
                                          format_func=lambda code: f"{FEATURE_LABELS[code]} ({code})")
        selected_class = class_picker.selectbox("Classes to display", ["Both classes", "Gamma", "Hadron"],
                                               help="Filter the histogram. The box plot retains both classes.")
        st.caption(FEATURE_DESCRIPTIONS[feature])
        distribution, outliers = st.columns(2, gap="medium")
        with distribution:
            st.markdown("**Value distribution**")
            _render_feature_histogram(histogram_data[feature], feature, selected_class)
        with outliers:
            st.markdown("**Spread and outliers by class**")
            _render_feature_boxplot(boxplot_data, feature)

    with st.expander("All feature distributions and box plots"):
        if st.checkbox("Show all ten measurements"):
            for name in FEATURE_COLUMNS:
                histogram, box = st.columns(2)
                with histogram:
                    _render_feature_histogram(histogram_data[name], name, selected_class, scope="all")
                with box:
                    _render_feature_boxplot(boxplot_data, name, scope="all")

    with st.expander("Feature correlations"):
        correlation = features.corr()
        heatmap = go.Figure(data=go.Heatmap(
            z=correlation.values, x=correlation.columns, y=correlation.index, zmin=-1, zmax=1,
            colorscale="RdBu", reversescale=True, colorbar_title="Correlation",
            hovertemplate="%{y} × %{x}<br>Correlation: %{z:.3f}<extra></extra>",
        ))
        heatmap.update_layout(height=360, margin={"l": 12, "r": 12, "t": 12, "b": 34})
        st.plotly_chart(heatmap, width="stretch", config={"displaylogo": False})
        st.caption("Pearson correlation describes linear association between measurements.")
    with st.expander("Descriptive statistics"):
        st.dataframe(features.describe().T, width="stretch")
        st.caption("All cleaned observations in original units, with outliers retained.")


render()
