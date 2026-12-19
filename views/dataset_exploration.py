from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from project_pages import DATASET_EXPLORATION
from utils.preprocessing import FEATURE_COLUMNS, separate_features_target


CLASS_NAMES = {0: "Gamma", 1: "Hadron"}
CLASS_COLORS = {"Gamma": "#B85C9E", "Hadron": "#9874CF"}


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


def _render_feature_histogram(histogram: dict, feature: str, selected_class: str) -> None:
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
        legend_title="Class",
        barmode="group",
    )
    st.plotly_chart(figure, width="stretch")


def _render_feature_boxplot(boxplot: dict, feature: str) -> None:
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
    st.plotly_chart(figure, width="stretch")


def render() -> None:
    st.title(DATASET_EXPLORATION.title)
    st.write(DATASET_EXPLORATION.description)

    try:
        data_directory = Path(__file__).resolve().parents[1] / "data"
        original_path = data_directory / "telescope_data.csv"
        cleaned_path = data_directory / "telescope_data_cleaned.csv"
        original_record_count, features, eda_data, histogram_data, boxplot_data = _load_eda_assets(
            str(original_path),
            str(cleaned_path),
            original_path.stat().st_mtime_ns,
            cleaned_path.stat().st_mtime_ns,
        )
    except (OSError, ValueError) as error:
        st.error(f"Could not load or prepare the dataset: {error}")
        return

    st.header("Dataset overview")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Records before cleaning", f"{original_record_count:,}")
    metric_columns[1].metric("Records after cleaning", f"{len(eda_data):,}")
    metric_columns[2].metric("Duplicate records removed", f"{original_record_count - len(eda_data):,}")
    metric_columns[3].metric("Features", str(len(FEATURE_COLUMNS)))
    st.caption("All charts and statistics use every row in the cleaned dataset. Values are shown without scaling or outlier removal.")

    st.subheader("Class distribution")
    class_counts = (
        eda_data["Class"]
        .value_counts()
        .reindex(["Gamma", "Hadron"], fill_value=0)
        .rename_axis("Class")
        .reset_index(name="Count")
    )
    class_counts["Percentage"] = class_counts["Count"] / len(eda_data) * 100
    class_counts["Label"] = class_counts.apply(
        lambda row: f"{row['Count']:,} ({row['Percentage']:.1f}%)", axis=1
    )
    class_figure = px.bar(
        class_counts,
        x="Class",
        y="Count",
        color="Class",
        color_discrete_map=CLASS_COLORS,
        text="Label",
        custom_data=["Percentage"],
        category_orders={"Class": ["Gamma", "Hadron"]},
        labels={"Count": "Events"},
    )
    class_figure.update_traces(
        textposition="outside",
        hovertemplate="%{x}<br>Count: %{y:,}<br>Percentage: %{customdata[0]:.1f}%<extra></extra>",
    )
    class_figure.update_layout(showlegend=False, yaxis_title="Number of events", xaxis_title=None)
    st.plotly_chart(class_figure, width="stretch")

    st.header("Feature Distributions")
    selected_class = st.selectbox(
        "Classes to display",
        ["Both classes", "Gamma", "Hadron"],
        help="Compare both classes together or focus on one class.",
    )
    for index in range(0, len(FEATURE_COLUMNS), 2):
        chart_columns = st.columns(2)
        for column, feature in zip(chart_columns, FEATURE_COLUMNS[index:index + 2]):
            with column:
                _render_feature_histogram(histogram_data[feature], feature, selected_class)

    st.subheader("Feature correlations")
    correlation = features.corr()
    heatmap = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=correlation.columns,
            y=correlation.index,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            colorbar_title="Correlation",
            hovertemplate="%{y} × %{x}<br>Correlation: %{z:.3f}<extra></extra>",
        )
    )
    heatmap.update_layout(xaxis_title="Feature", yaxis_title="Feature")
    st.plotly_chart(heatmap, width="stretch")

    st.subheader("Outlier exploration")
    for index in range(0, len(FEATURE_COLUMNS), 2):
        chart_columns = st.columns(2)
        for column, feature in zip(chart_columns, FEATURE_COLUMNS[index:index + 2]):
            with column:
                _render_feature_boxplot(boxplot_data, feature)

    st.header("Descriptive statistics")
    st.dataframe(features.describe().T, width="stretch")


render()
