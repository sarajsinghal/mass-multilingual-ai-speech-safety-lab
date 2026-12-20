"""Settings: Project Management, Provider Status, Database Backups & Safe Demo Reset."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mass_lab.config import DB_PATH
from mass_lab.data.demo_seed import seed_demo_data
from mass_lab.db.database import backup_database, execute_write, fetch_all, new_id, utc_now_iso
from mass_lab.providers.registry import get_all_provider_statuses
from mass_lab.ui.components import render_page_header

render_page_header(
    "Settings",
    subtitle="Project Management, Model/Provider Availability, Backups & Demo Environment Controls",
)

col_proj, col_prov = st.columns([1.0, 1.3], gap="medium")

with col_proj:
    with st.container(border=True):
        st.subheader("Create New Evaluation Project")
        with st.form("create_project_form"):
            p_name = st.text_input("Project name", value="Custom Hinglish Safety Study")
            p_dom = st.text_input("Domain", value="Customer Support AI")
            p_desc = st.text_area("Description", value="User evaluation workspace separate from synthetic demo data.", height=70)
            if st.form_submit_button("Create Project", type="primary"):
                pid = new_id("proj")
                execute_write(
                    """
                    INSERT INTO projects (id, name, description, domain, created_at, is_demo)
                    VALUES (?, ?, ?, ?, ?, 0);
                    """,
                    (pid, p_name.strip() or "Untitled Project", p_desc, p_dom, utc_now_iso()),
                )
                st.session_state["active_project_id"] = pid
                st.success(f"Created project `{pid}`.")
                st.rerun()

    with st.container(border=True):
        st.subheader("Database & Demo Controls")
        st.caption(f"SQLite Path: `{DB_PATH}`")
        c1, c2 = st.columns(2)
        if c1.button("Backup SQLite Database", width="stretch"):
            bpath = backup_database()
            if bpath:
                st.success(f"Backup created: `{bpath.name}`")
            else:
                st.info("No database file found to back up.")
        if c2.button("Reset Synthetic Demo Data", width="stretch"):
            seed_demo_data(force_reset=True)
            st.success("Synthetic demo records reset. All user-created projects and uploads were preserved.")
            st.rerun()

with col_prov:
    with st.container(border=True):
        st.subheader("AI Model & Provider Availability")
        st.caption(
            "API keys are read exclusively from environment variables or `.streamlit/secrets.toml` — never hardcoded or stored in SQLite."
        )
        statuses = get_all_provider_statuses()
        rows = [
            {
                "Provider": s.name,
                "Mode": s.mode,
                "Status": "Available" if s.available else "Unavailable",
                "Models": ", ".join(s.models) if s.models else "None",
                "Details": s.details,
            }
            for s in statuses
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, alt="AI provider availability status")
