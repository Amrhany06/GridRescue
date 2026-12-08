"""GridRescue app. Run: streamlit run app/dashboard.py"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'src'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app import theme  # noqa: E402

st.set_page_config(page_title='GridRescue · Outage early warning', page_icon=':material/bolt:', layout='wide',
                   initial_sidebar_state='collapsed')
theme.setup()

pages = [
    st.Page('views/home.py', title='Overview', icon=':material/home:', default=True),
    st.Page('views/try_model.py', title='Try the model', icon=':material/bolt:', url_path='try'),
    st.Page('views/results.py', title='How good is it?', icon=':material/monitoring:', url_path='results'),
    st.Page('views/method.py', title='Data and method', icon=':material/database:', url_path='method'),
]
st.navigation(pages, position='top').run()
