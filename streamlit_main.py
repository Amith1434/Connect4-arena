"""Multi-page Streamlit entry point combining Existing App and Bot Arena."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Connect-4 MLOps Arena",
    page_icon="🕹️",
    layout="wide",
)

pages = st.navigation(
    [
        st.Page("pages_existing.py", title="Existing App", icon="🎮"),
        st.Page("pages_arena.py", title="Bot Arena", icon="🤖"),
    ]
)
pages.run()
