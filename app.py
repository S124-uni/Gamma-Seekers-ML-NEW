from pathlib import Path

import streamlit as st

from project_pages import ROADMAP


STYLESHEET = Path(__file__).resolve().parent / "assets" / "homepage.css"


def main() -> None:
    """Register the pages, render the shared sidebar, and run the active page."""
    st.set_page_config(page_title="Gamma Seekers", layout="wide")
    pages = [
        st.Page("views/home.py", title="Home", default=True),
        *(
            st.Page(page.source, title=page.title, url_path=page.slug)
            for page in ROADMAP
        ),
    ]
    current_page = st.navigation(pages, position="hidden")
    st.html(STYLESHEET)

    with st.sidebar:
        st.html('<p class="gs-sidebar gs-brand">Gamma Seekers</p>')
        for page in pages:
            st.page_link(page)

    current_page.run()


if __name__ == "__main__":
    main()
