from pathlib import Path

import streamlit as st

from project_pages import DATASET_EXPLORATION, FEATURE_IMPORTANCE, MODEL_COMPARISON, MODEL_TRAINING, PREDICTION


from utils.access import is_admin


STYLESHEET = Path(__file__).resolve().parent / "assets" / "homepage.css"


@st.fragment(run_every=15)
def check_admin_expiry() -> None:
    """Refresh the page if the server-side administrative grant has expired."""
    if not is_admin():
        st.rerun()


def main() -> None:
    """Register the existing routes and render the grouped dashboard navigation."""
    st.set_page_config(page_title="Gamma Seekers", page_icon=":material/flare:", layout="wide")
    workspace = [
        st.Page("views/home.py", title="Home", icon=":material/space_dashboard:", default=True),
        st.Page("views/user_portal.py", title="User Portal", icon=":material/online_prediction:", url_path="user-portal"),
        st.Page(DATASET_EXPLORATION.source, title=DATASET_EXPLORATION.title,
                icon=":material/database:", url_path=DATASET_EXPLORATION.slug),
        st.Page(MODEL_COMPARISON.source, title=MODEL_COMPARISON.title,
                icon=":material/leaderboard:", url_path=MODEL_COMPARISON.slug),
        st.Page(FEATURE_IMPORTANCE.source, title=FEATURE_IMPORTANCE.title,
                icon=":material/bar_chart:", url_path=FEATURE_IMPORTANCE.slug),
    ]
    operations = [
        st.Page(MODEL_TRAINING.source, title=MODEL_TRAINING.title,
                icon=":material/model_training:", url_path=MODEL_TRAINING.slug),
        st.Page(PREDICTION.source, title=PREDICTION.title,
                icon=":material/fact_check:", url_path=PREDICTION.slug),
        st.Page("views/admin_portal.py", title="Admin Portal",
                icon=":material/admin_panel_settings:", url_path="admin-portal"),
    ]
    current_page = st.navigation(workspace + operations, position="hidden")
    st.html(STYLESHEET)

    with st.sidebar:
        st.html('<div class="gs-sidebar-brand"><span aria-hidden="true">γ</span><strong>Gamma Seekers</strong></div>')
        for label, pages in (("Workspace", workspace), ("Model operations", operations)):
            st.html(f'<p class="gs-nav-heading">{label}</p>')
            for page in pages:
                st.page_link(page)

    if is_admin():
        check_admin_expiry()
    current_page.run()


if __name__ == "__main__":
    main()
