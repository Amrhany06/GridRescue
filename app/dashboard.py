"""GridRescue — Interactive Streamlit Application Entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from app.ui_theme import inject_theme_css  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title='GridRescue | Power-Outage Escalation Research',
        layout='wide',
        initial_sidebar_state='auto',
    )
    inject_theme_css()

    pages = [
        st.Page('views/p1_overview.py', title='Overview', default=True),
        st.Page('views/p2_big_data_explorer.py', title='Big Data Explorer', url_path='explorer'),
        st.Page('views/p3_model_laboratory.py', title='Model Laboratory', url_path='model-lab'),
        st.Page('views/p4_historical_replay.py', title='Historical Prediction Replay', url_path='replay'),
        st.Page('views/p5_explainable_ai.py', title='Explainable AI & Research', url_path='explainability'),
    ]

    with st.sidebar:
        st.markdown('**GridRescue Platform**')
        st.caption('2018-2021 EAGLE-I Archive | 2022 Holdout Sealed')

    nav = st.navigation(pages)
    nav.run()


if __name__ == '__main__':
    main()
