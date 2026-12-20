"""MASS Lab — Multilingual AI, Speech & Safety Lab entrypoint."""

from __future__ import annotations

import streamlit as st

from mass_lab.config import PALETTE
from mass_lab.data.demo_seed import DEMO_PROJECT_ID, seed_demo_data
from mass_lab.db.database import fetch_all, init_db

st.set_page_config(
    page_title="MASS Lab — Multilingual AI, Speech & Safety Lab",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize SQLite schema & deterministic synthetic demo records on first launch
init_db()
seed_demo_data(force_reset=False)

if "active_project_id" not in st.session_state:
    st.session_state["active_project_id"] = DEMO_PROJECT_ID

# Sidebar branding & project selector (PicnicHealth-inspired clinical operations layout)
with st.sidebar:
    st.html(
        f"""
        <div style="display:flex;align-items:center;gap:10px;padding:4px 0 10px 0;">
            <div style="width:32px;height:32px;border-radius:8px;background:{PALETTE['primary']};
                        display:flex;align-items:center;justify-content:center;color:#FFFFFF;font-weight:700;font-size:16px;">
                M
            </div>
            <div>
                <div style="font-weight:700;font-size:16px;color:{PALETTE['primary']};line-height:1.1;">MASS Lab</div>
                <div style="font-size:11px;color:{PALETTE['text_secondary']};">Speech · NLP · Safety · Governance</div>
            </div>
        </div>
        """
    )

    projects = fetch_all("SELECT id, name, domain, is_demo FROM projects ORDER BY is_demo DESC, created_at DESC;")
    if projects:
        proj_map = {p["id"]: p for p in projects}
        proj_ids = list(proj_map.keys())
        default_idx = proj_ids.index(st.session_state["active_project_id"]) if st.session_state["active_project_id"] in proj_ids else 0
        selected_id = st.selectbox(
            "Active study / project",
            options=proj_ids,
            index=default_idx,
            format_func=lambda pid: f"{proj_map[pid]['name']}",
            key="sidebar_project_selector",
        )
        st.session_state["active_project_id"] = selected_id
        active_proj = proj_map[selected_id]
        st.caption(f"Domain: {active_proj['domain']}")

pages = {
    "Overview": [
        st.Page("app_pages/0_dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    ],
    "Workspaces": [
        st.Page("app_pages/1_speech_intelligence.py", title="Speech Intelligence", icon=":material/graphic_eq:"),
        st.Page("app_pages/2_language_quality.py", title="Language Quality Studio", icon=":material/translate:"),
        st.Page("app_pages/3_safety_evaluation.py", title="Safety Evaluation", icon=":material/shield:"),
        st.Page("app_pages/4_privacy_guardrails.py", title="Privacy & Guardrails", icon=":material/enhanced_encryption:"),
        st.Page("app_pages/5_governance_risk.py", title="Governance & Risk", icon=":material/gavel:"),
        st.Page("app_pages/6_evaluation_centre.py", title="Evaluation Centre", icon=":material/analytics:"),
    ],
    "System": [
        st.Page("app_pages/7_settings.py", title="Settings", icon=":material/settings:"),
        st.Page("app_pages/8_documentation.py", title="Documentation", icon=":material/menu_book:"),
    ],
}

pg = st.navigation(pages)

with st.sidebar:
    st.divider()
    st.html(
        f"""
        <div style="display:flex;align-items:center;gap:10px;padding:4px 0;">
            <div style="width:32px;height:32px;border-radius:999px;background:{PALETTE['success']};
                        color:#FFFFFF;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:12px;">
                ML
            </div>
            <div>
                <div style="font-size:13px;font-weight:600;color:{PALETTE['text_main']};">Ananya Rao</div>
                <div style="font-size:11px;color:{PALETTE['text_secondary']};">AI Safety & Speech Lead</div>
            </div>
        </div>
        """
    )

pg.run()
