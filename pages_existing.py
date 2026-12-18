"""Page A wrapper that runs the unmodified app.py inside st.navigation."""

from __future__ import annotations

import runpy
from pathlib import Path

import streamlit as st


def render_existing_app() -> None:
    """Execute app.py unmodified while suppressing duplicate set_page_config calls."""
    original_set_page_config = st.set_page_config
    st.set_page_config = lambda *args, **kwargs: None  # type: ignore[assignment]
    try:
        app_path = Path(__file__).parent / "app.py"
        runpy.run_path(str(app_path), run_name="__main__")
    finally:
        st.set_page_config = original_set_page_config  # type: ignore[assignment]


render_existing_app()
