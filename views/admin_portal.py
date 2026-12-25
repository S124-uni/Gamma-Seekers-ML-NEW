"""Authenticate and display the administrator's scientific monitoring workspace."""

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitAPIException

from utils.access import GOOGLE_PROVIDER, admin_email, admin_settings, is_admin
from utils.admin_dashboard_ui import show_dashboard
from utils.model_evaluation import confusion_table, report_table
from utils.model_registry import activate_bundle, compare_bundles, resolve_experiment, select_best, workspace_versions
from utils.presentation import page_header


def sign_in():
    """Display a Google sign-in page and return the allowed verified email."""
    if admin_settings() is None:
        st.info("Administrator sign-in is unavailable until Google sign-in and the administrator email allowlist are configured.")
        st.stop()
    if not st.user.is_logged_in:
        with st.container(border=True, key="gs_panel_admin_login"):
            st.subheader("Administrator sign-in")
            st.write("Use an authorized Google account to open scientific diagnostics.")
            if st.button("Sign in with Google", type="primary", icon=":material/login:"):
                try:
                    st.login(GOOGLE_PROVIDER)
                except (OSError, StreamlitAPIException):
                    st.error("Google sign-in could not start. Check the server's authentication configuration.")
        st.stop()

    identity = admin_email()
    if identity is None:
        st.error("This Google account does not have administrator access, or its session expired.")
        sign_out()
        st.stop()
    return identity


def sign_out():
    """Remove privileged transient data and end this Streamlit session."""
    if st.button("Sign out", icon=":material/logout:"):
        for key in ("review_activation", "activation_pending", "activation_notice", "prediction_test_scope",
                    "prediction_test_result", "prediction_test_sample", "prediction_model_reports"):
            st.session_state.pop(key, None)
        st.logout()
        st.stop()


def show_workspace_operations(dataset, approved):
    """Preserve the prior separately guarded workspace controls."""
    if not is_admin():
        return
    with st.expander("Existing workspace operations"):
        with st.container(border=True, key="gs_panel_operations"):
            st.subheader("Model operations")
            training, comparison, scoring = st.columns(3)
            training.page_link("views/model_training.py", label="Open Model Training", icon=":material/model_training:")
            comparison.page_link("views/model_comparison.py", label="Review model results", icon=":material/leaderboard:")
            scoring.page_link("views/prediction.py", label="Evaluate approved model", icon=":material/fact_check:")
        if dataset is not None:
            with st.container(border=True, key="gs_panel_activation"):
                st.subheader("Public model activation")
                if approved is None:
                    st.caption("No public prediction model is active in this server mode.")
                else:
                    st.caption(f"Active · {approved.name} · {approved.version} · {approved.metadata['artifact_sha256'][:16]}")
                if notice := st.session_state.pop("activation_notice", None):
                    st.success(notice)
                if st.button("Review candidates for activation", icon=":material/fact_check:"):
                    st.session_state["review_activation"] = True
                if st.session_state.get("review_activation"):
                    records, errors = compare_bundles(dataset)
                    best = select_best(records) if not errors else None
                    st.subheader("Verified candidates")
                    st.caption("Ranked by mean training-CV Macro F1, then CV accuracy and configuration name.")
                    rows = [{
                        "Configuration": row.name,
                        "CV macro F1": row.cv.get("f1_macro", {}).get("mean"),
                        "CV accuracy": row.cv.get("accuracy", {}).get("mean"),
                        "Activation status": (
                            "Active" if approved and row.reference() == approved.reference()
                            else "CV winner" if row is best
                            else "Candidate" if row.eligible
                            else "Separate NB benchmark"
                        ),
                    } for row in records.values()]
                    if rows:
                        st.dataframe(
                            pd.DataFrame(rows).sort_values("CV macro F1", ascending=False, na_position="last"),
                            hide_index=True,
                            column_config={field: st.column_config.NumberColumn(format="%.4f")
                                           for field in ("CV macro F1", "CV accuracy")},
                        )
                    if best is None:
                        st.session_state.pop("activation_pending", None)
                        st.warning("Activation is unavailable until all configurations verify.")
                    else:
                        st.write(f"**CV winner** · {best.name} · {best.cv['f1_macro']['mean']:.4f} macro F1")
                        current = approved.reference() if approved else None
                        confirmation = (best.reference(), current)
                        if current == best.reference():
                            st.session_state.pop("activation_pending", None)
                            st.info("The verified CV winner is already active.")
                        else:
                            if st.button("Activate verified CV winner"):
                                st.session_state["activation_pending"] = confirmation
                            if st.session_state.get("activation_pending") == confirmation:
                                st.warning(f"Confirm that you want to activate {best.name} for public prediction in this server mode.")
                                confirm, cancel = st.columns(2)
                                if confirm.button("Confirm model activation", type="primary"):
                                    try:
                                        activate_bundle(best.name, dataset)
                                    except (OSError, ValueError) as error:
                                        st.error(str(error))
                                    else:
                                        st.session_state.pop("activation_pending", None)
                                        st.session_state["activation_notice"] = f"{best.name} is approved for public use."
                                        st.rerun()
                                if cancel.button("Cancel activation"):
                                    st.session_state.pop("activation_pending", None)
                                    st.rerun()
                            else:
                                st.session_state.pop("activation_pending", None)

            with st.expander("Inspect a saved workspace version"):
                versions = workspace_versions()
                if not versions:
                    st.caption("No workspace versions have been saved.")
                selected = st.selectbox("Workspace model version", versions, index=None,
                                        format_func=lambda item: f"{item[0]} · {item[1]}")
                if st.button("Verify and evaluate saved version", disabled=selected is None) and selected is not None:
                    name, version_id = selected
                    try:
                        record = resolve_experiment(name, version_id, dataset)
                    except (OSError, ValueError, EOFError) as error:
                        st.error(str(error))
                    else:
                        st.json(record.reference(), expanded=False)
                        st.table(confusion_table(record.test))
                        st.table(report_table(record.test))
                        st.caption(f"Historical ROC AUC {record.roc['auc']:.6f}")


def render():
    page_header("Admin Portal", "Monitor verified model performance and dataset integrity.")
    identity = sign_in()
    if not is_admin():
        st.stop()
    welcome, account = st.columns([2, 1])
    with welcome:
        st.subheader("Welcome, administrator")
        st.text(f"Signed in as {identity}")
    with account:
        sign_out()
    dataset, record = show_dashboard()
    show_workspace_operations(dataset, record)


render()
