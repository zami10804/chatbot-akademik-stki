"""
Chatbot Akademik STKI — antarmuka Streamlit.

Jalankan:
    pip install -r requirements.txt
    streamlit run streamlit_app.py
"""
import os
import sys

import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

st.set_page_config(
    page_title="Chatbot Akademik STKI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "Aplikasi": [
        st.Page("ui/page_chat.py", title="Chatbot", icon=":material/chat:", url_path="chatbot", default=True),
    ],
    "Analisis Model": [
        st.Page("ui/page_evaluasi.py", title="Evaluasi", icon=":material/monitoring:", url_path="evaluasi"),
        st.Page("ui/page_clustering.py", title="Clustering Topik", icon=":material/hub:", url_path="clustering"),
    ],
    "Lainnya": [
        st.Page("ui/page_dataset.py", title="Dataset & Tentang", icon=":material/dataset:", url_path="dataset"),
    ],
}

nav = st.navigation(pages, position="sidebar")
nav.run()
