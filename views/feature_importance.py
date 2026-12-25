"""Comparable feature importance for verified fitted configurations."""

import numpy as np
import pandas as pd
import streamlit as st

from project_pages import FEATURE_DESCRIPTIONS, FEATURE_IMPORTANCE
from utils.access import is_admin
from utils.feature_importance import DEVIATION, MEAN, REPEATS, SEED, load_recorded_permutation, permutation_table
from utils.model_registry import REVIEWED_MODEL_NAMES, compare_bundles, resolve_bundle, select_best, show_approved_model
from utils.presentation import FEATURE_LABELS, page_header
from utils.session_dataset import get_session_dataset


def show_permutation_importance(table):
    with st.container(border=True, key="gs_panel_importance"):
        st.subheader("Impact on model performance")
        st.vega_lite_chart(table, {
            "height": max(230, 30 * len(table)),
            "mark": {"type": "bar", "cornerRadiusEnd": 4},
            "encoding": {
                "x": {"field": MEAN, "type": "quantitative", "scale": {"zero": True},
                      "title": "Mean drop in Macro F1"},
                "y": {"field": "Feature", "type": "nominal", "title": None,
                      "sort": {"field": "Rank", "order": "ascending"}},
                "color": {"condition": {"test": "datum.Rank <= 3", "value": "#6449c9"}, "value": "#969fbb"},
                "tooltip": [
                    {"field": "Rank", "type": "ordinal"},
                    {"field": "Feature", "type": "nominal"},
                    {"field": MEAN, "type": "quantitative", "format": "+.6f"},
                    {"field": DEVIATION, "type": "quantitative", "format": ".6f"},
                ],
            },
        }, width="stretch")
        st.caption("A larger drop means the fitted model relied more on that measurement.")
    st.subheader("Three highest mean decreases")
    for column, feature in zip(st.columns(3), table["Feature"].head(3)):
        with column, st.container(border=True):
            st.markdown(f"**{FEATURE_LABELS[feature]}**")
            st.caption(f"{feature} · {FEATURE_DESCRIPTIONS[feature]}")
    with st.expander("Numerical results"):
        st.dataframe(table, hide_index=True, column_config={
            MEAN: st.column_config.NumberColumn(format="%+.6f"),
            DEVIATION: st.column_config.NumberColumn(format="%.6f"),
        })

def show_native_importance(record):
    if record.algorithm not in ("Decision Tree", "Random Forest", "XGBoost"):
        return
    method = "Average gain" if record.algorithm == "XGBoost" else "Impurity reduction"
    if not st.checkbox(f"Show model-native {method.lower()}", key=f"native_{record.name}"):
        return
    values = record.model.feature_importances_
    names = record.metadata["feature_order"]
    if record.algorithm == "XGBoost":
        gain = record.model.get_booster().get_score(importance_type="gain")
        ordered = np.asarray([gain.get(feature, 0.0) for feature in names])
        if not ordered.sum() or not np.allclose(ordered / ordered.sum(), values):
            st.error("Recorded model-native importance does not agree with normalized gain.")
            return
    st.caption(f"Supplementary model-native method · {method}. These shares use a different measure from permutation scores.")
    table = pd.DataFrame({"Feature": names, f"{method} share": values}).sort_values(
        f"{method} share", ascending=False, kind="stable",
    )
    st.dataframe(table, hide_index=True, column_config={
        f"{method} share": st.column_config.NumberColumn(format="percent"),
    })


def render():
    page_header(FEATURE_IMPORTANCE.title, "See which telescope measurements the fitted model relies on.")
    dataset = get_session_dataset()
    if dataset is None:
        return
    approved = show_approved_model(dataset)
    best = approved
    if best is None:
        records, errors = compare_bundles(dataset)
        best = select_best(records) if not errors else None
        if best is not None:
            st.info("Showing the verified training-CV winner while no public model is active.")
    options = list(REVIEWED_MODEL_NAMES)
    name = st.selectbox("Model configuration", options, index=options.index(best.name) if best else 0)
    try:
        record = resolve_bundle(name, dataset)
        if best and name == best.name:
            st.caption(f"{'Approved public model' if approved else 'Training-CV winner'} · {name}")
        with st.expander("Method and limitations"):
            st.write("Shuffle one feature at a time and measure the decrease in Macro F1, "
                     "which weights Gamma and Hadron equally.")
            st.caption(f"{len(dataset.test[1]):,} historical test events · {REPEATS} shuffles per feature · seed {SEED}")
            st.caption("Negative values mean shuffling improved the score. Correlated measurements can share importance. "
                       "These diagnostics describe an already examined partition.")
            if is_admin():
                st.caption(f"{record.version} · Artifact {record.metadata['artifact_sha256'][:16]}")
        cache = st.session_state.setdefault("feature_importance_reports", {})
        key = (dataset.fingerprint, record.result.metadata_digest, REPEATS, SEED, MEAN)
        table = cache.get(key)
        if table is None:
            table = load_recorded_permutation(record, dataset)
            if table is not None:
                cache[key] = table
        if table is None and st.button("Calculate permutation importance"):
            with st.spinner("Scoring shuffled measurements on the full test partition…"):
                table = permutation_table(record, dataset.test)
            cache[key] = table
        if table is None:
            st.info("Calculate importance for this configuration. Full-partition SVM scoring took about 15–16 minutes in local verification.")
        else:
            show_permutation_importance(table)
        with st.expander("Supplementary model-native explanation"):
            show_native_importance(record)
            if record.algorithm not in ("Decision Tree", "Random Forest", "XGBoost"):
                st.caption("The common permutation method is available for this configuration.")
    except (OSError, ValueError, EOFError) as error:
        st.error(f"Feature importance is unavailable. {error}")
    st.markdown("[MAGIC Telescope measurement definitions](https://archive.ics.uci.edu/dataset/159/magic%2Bgamma%2Btelescope)")


if __name__ == "__main__":
    render()
