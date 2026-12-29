"""ATLAS — Intelligent Data Quality & Data Mapping Platform."""

from __future__ import annotations

import logging
import streamlit as st

from database.db import initialize_db
from modules.mapping import seed_default_target_schema
from modules.ingestion import RAW_DIR, recover_uploads
from modules.storage import PROCESSED_DIR, recover_pending_outputs
from modules.deletion import recover_deletions
from pages import (anomaly_detection, audit_history, cleaning_studio, ingestion, mapping_center,
                   overview, profiler, quality_rules, settings, validation_reports)

st.set_page_config(
    page_title="ATLAS | Data Operations",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize_db()
try:
    recover_deletions(RAW_DIR, PROCESSED_DIR)
    recover_uploads()
    recover_pending_outputs()
except (OSError, ValueError):
    logging.getLogger(__name__).exception("An interrupted file operation needs recovery.")
seed_default_target_schema()

st.markdown("""
<style>
:root { --atlas-navy:#101b2d; --atlas-blue:#2878d0; --atlas-ink:#182334; --atlas-muted:#657287; }
html, body, [class*="css"] { font-family:'Segoe UI',Arial,sans-serif; }
.stApp { background:#f5f7fb; color:var(--atlas-ink); }
[data-testid="stSidebar"] { background:var(--atlas-navy); border-right:1px solid #26364c; }
[data-testid="stSidebar"] * { color:#dbe5f1; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 10px; border-radius:8px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#1d2d43; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#aab9cc; }
[data-testid="stMetric"] { background:#fff; border:1px solid #e5eaf1; border-radius:12px; padding:15px 17px; box-shadow:0 2px 9px rgba(24,42,66,.035); }
[data-testid="stMetricLabel"] { color:#617086; font-size:.82rem; }
[data-testid="stMetricValue"] { color:#162338; font-family:'Segoe UI',Arial,sans-serif; font-size:1.55rem; font-weight:700; }
h1,h2,h3 { font-family:'Segoe UI',Arial,sans-serif !important; color:#152237; letter-spacing:-.025em; }
h1 { font-size:2.1rem !important; }
[data-testid="stDataFrame"] { border:1px solid #e5eaf1; border-radius:10px; overflow:hidden; }
.eyebrow { font-size:.72rem; font-weight:700; letter-spacing:.12em; color:#2878d0; margin:0 0 .3rem; }
.atlas-brand { font-family:'Segoe UI',Arial,sans-serif; color:white; font-weight:800; font-size:1.35rem; letter-spacing:.08em; }
.atlas-tagline { color:#9eafc4 !important; font-size:.72rem; margin-top:-.3rem; }
.workflow-step { display:flex; gap:12px; align-items:flex-start; padding:11px 0; border-bottom:1px solid #e9edf3; }
.step-number { display:inline-flex; width:29px; height:29px; align-items:center; justify-content:center; color:#2878d0; background:#eaf3ff; border-radius:8px; font-size:.74rem; font-weight:700; flex-shrink:0; }
.muted-text { color:#6b788a; font-size:.83rem; margin-top:2px; }
.phase-note { margin-top:22px; border:1px solid #d9e7f8; background:#eef6ff; color:#355a83; border-radius:10px; padding:12px 15px; font-size:.88rem; }
button[kind="primary"] { background:#2878d0; border-color:#2878d0; }
</style>
""", unsafe_allow_html=True)

pages = [
    st.Page(overview.render, title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
    st.Page(ingestion.render, title="Data Ingestion", icon=":material/upload_file:", url_path="ingestion"),
    st.Page(profiler.render, title="Data Profiler", icon=":material/analytics:", url_path="profiler"),
    st.Page(mapping_center.render, title="Mapping Center", icon=":material/account_tree:", url_path="mapping"),
    st.Page(cleaning_studio.render, title="Cleaning Studio", icon=":material/cleaning_services:", url_path="cleaning"),
    st.Page(quality_rules.render, title="Quality Rules", icon=":material/rule:", url_path="quality"),
    st.Page(anomaly_detection.render, title="Anomaly Detection", icon=":material/warning:", url_path="anomalies"),
    st.Page(validation_reports.render, title="Validation & Reports", icon=":material/fact_check:", url_path="validation"),
    st.Page(audit_history.render, title="Audit History", icon=":material/history:", url_path="audit"),
    st.Page(settings.render, title="Settings", icon=":material/settings:", url_path="settings"),
]
page = st.navigation(pages, position="hidden")
with st.sidebar:
    st.markdown('<div class="atlas-brand">ATLAS</div><div class="atlas-tagline">Intelligent Data Quality &amp; Data Mapping Platform</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("WORKSPACE NAVIGATION")
    for navigation_page in pages:
        st.page_link(navigation_page, label=navigation_page.title, icon=navigation_page.icon)
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("WORKFLOW MODULES")
    st.caption("Local workspace · SQLite")
page.run()
