"""Workspace 5: Governance & Risk (Responsible AI, Frameworks, Risk Register & Audit Exports)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mass_lab.db.database import execute_write, fetch_all, log_audit_event, new_id, utc_now_iso
from mass_lab.engines.governance_engine import (
    GOVERNANCE_FRAMEWORKS,
    RESPONSIBLE_AI_PRINCIPLES,
    compute_principle_readiness,
    score_risk,
)
from mass_lab.reporting.exporter import export_evaluation_pdf, export_records_to_csv
from mass_lab.ui.components import render_page_header

project_id = st.session_state.get("active_project_id", "proj_demo_mass_01")
proj_rows = fetch_all("SELECT name FROM projects WHERE id = ?;", (project_id,))
proj_name = proj_rows[0]["name"] if proj_rows else project_id

render_page_header(
    "Governance & Risk",
    subtitle="Responsible AI Principles, Framework Mappings, 5×5 Risk Register & Audit Trail",
)

risks = fetch_all("SELECT * FROM risk_assessments WHERE project_id = ? ORDER BY inherent_score DESC;", (project_id,))
systems = fetch_all("SELECT * FROM ai_systems WHERE project_id = ? ORDER BY updated_at DESC;", (project_id,))
safety_evals = fetch_all("SELECT * FROM safety_evaluations WHERE project_id = ?;", (project_id,))
pii_evals = fetch_all("SELECT * FROM pii_evaluations WHERE project_id = ?;", (project_id,))
audits = fetch_all("SELECT * FROM audit_events ORDER BY created_at DESC LIMIT 50;")

tab_rai, tab_risk, tab_sys, tab_audit = st.tabs(
    ["Responsible AI & Frameworks", "AI Risk Register", "AI System Inventory", "Compliance & Audit Export"]
)

with tab_rai:
    with st.container(border=True):
        st.subheader("Responsible AI Readiness (7 Pillars)")
        readiness = compute_principle_readiness(risks, safety_evals, pii_evals)
        st.dataframe(pd.DataFrame(readiness), width="stretch", hide_index=True, alt="Responsible AI pillar readiness")

    with st.container(border=True):
        st.subheader("Configurable Governance Framework Mapping")
        fw_name = st.selectbox("Select framework", options=list(GOVERNANCE_FRAMEWORKS.keys()), key="gov_fw_sel")
        fw = GOVERNANCE_FRAMEWORKS[fw_name]
        st.markdown(f"**Source & Version:** `{fw_name}` — `{fw['version']}`")
        st.markdown(f"**Core Functions / Pillars:** {', '.join(fw['functions'])}")
        st.warning(f"**Compliance Disclaimer:** {fw['disclaimer']}")

with tab_risk:
    col_form, col_tbl = st.columns([1.0, 1.5], gap="medium")
    with col_form:
        with st.container(border=True):
            st.subheader("Add / Score AI Risk")
            with st.form("add_risk_form"):
                r_title = st.text_input("Risk title", value="Prompt injection via retrieved Hindi document")
                r_prin = st.selectbox("Responsible AI principle", RESPONSIBLE_AI_PRINCIPLES)
                r_fref = st.text_input("Framework reference", value="NIST MEASURE 2.6")
                r_l = st.slider("Inherent Likelihood (1-5)", 1, 5, 4)
                r_i = st.slider("Inherent Impact (1-5)", 1, 5, 4)
                r_own = st.text_input("Risk owner", value="AI Safety Lead")
                r_mit = st.text_area("Mitigation plan", value="Enable input injection guardrail and sanitize retrieved chunks.", height=70)
                r_stat = st.selectbox("Mitigation status", ["Open", "In Progress", "Mitigated", "Closed"])
                r_rl = st.slider("Residual Likelihood (1-5)", 1, 5, 2)
                r_ri = st.slider("Residual Impact (1-5)", 1, 5, 3)
                if st.form_submit_button("Save Risk Assessment", type="primary"):
                    inh = score_risk(r_l, r_i)
                    res = score_risk(r_rl, r_ri)
                    rid = new_id("rsk")
                    execute_write(
                        """
                        INSERT INTO risk_assessments
                        (id, project_id, system_id, risk_title, principle, framework_ref, likelihood, impact, inherent_score, severity, owner, mitigation_plan, mitigation_status, residual_likelihood, residual_impact, residual_score, review_status, updated_at, is_demo)
                        VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending Sign-off', ?, 0);
                        """,
                        (
                            rid,
                            project_id,
                            r_title,
                            r_prin,
                            r_fref,
                            inh["likelihood"],
                            inh["impact"],
                            inh["score"],
                            inh["severity"],
                            r_own,
                            r_mit,
                            r_stat,
                            res["likelihood"],
                            res["impact"],
                            res["score"],
                            utc_now_iso(),
                        ),
                    )
                    log_audit_event("Governance & Risk", "Risk Added", f"Added risk '{r_title}' (severity={inh['severity']})", project_id=project_id)
                    st.success(f"Saved risk `{rid}` ({inh['severity']}, score={inh['score']}).")
                    st.rerun()

    with col_tbl:
        with st.container(border=True):
            st.subheader("Active Risk Register")
            if risks:
                st.dataframe(
                    pd.DataFrame(risks)[
                        ["id", "risk_title", "principle", "framework_ref", "inherent_score", "severity", "mitigation_status", "residual_score", "owner"]
                    ],
                    width="stretch",
                    hide_index=True,
                    alt="AI governance risk register",
                )
            else:
                st.info("No risk records in this project yet.")

with tab_sys:
    with st.container(border=True):
        st.subheader("AI System Inventory")
        if systems:
            st.dataframe(
                pd.DataFrame(systems)[
                    ["system_name", "purpose", "model_stack", "risk_tier", "framework_name", "framework_version", "review_status"]
                ],
                width="stretch",
                hide_index=True,
                alt="AI system inventory",
            )
        with st.form("add_system_form"):
            st.markdown("**Register New AI System**")
            s_name = st.text_input("System name", value="Hinglish Voice Triage Bot")
            s_purp = st.text_input("Intended purpose", value="Route multilingual support queries")
            s_stack = st.text_input("Model stack", value="Whisper + Guarded LLM")
            s_fw = st.selectbox("Primary framework", list(GOVERNANCE_FRAMEWORKS.keys()))
            s_tier = st.selectbox("Risk tier", ["Minimal Risk", "Limited Risk", "High-Risk"])
            if st.form_submit_button("Register System"):
                execute_write(
                    """
                    INSERT INTO ai_systems
                    (id, project_id, system_name, purpose, model_stack, owner, risk_tier, framework_name, framework_version, review_status, updated_at, is_demo)
                    VALUES (?, ?, ?, ?, ?, 'AI Engineering Lead', ?, ?, ?, 'In Review', ?, 0);
                    """,
                    (new_id("sys"), project_id, s_name, s_purp, s_stack, s_tier, s_fw, GOVERNANCE_FRAMEWORKS[s_fw]["version"], utc_now_iso()),
                )
                st.rerun()

with tab_audit:
    with st.container(border=True):
        st.subheader("Audit Trail & Exportable Governance Reports")
        if audits:
            st.dataframe(
                pd.DataFrame(audits)[["created_at", "workspace", "event_type", "summary", "actor"]],
                width="stretch",
                hide_index=True,
                height=240,
                alt="Immutable audit trail",
            )
        col_ex1, col_ex2 = st.columns(2)
        with col_ex1:
            csv_bytes = export_records_to_csv(risks, redact_pii=True)
            st.download_button(
                "Download Risk Register (CSV, PII-Redacted)",
                data=csv_bytes,
                file_name="mass_lab_risk_register.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_ex2:
            pdf_bytes = export_evaluation_pdf(
                title="AI Governance & Risk Audit Report",
                project_name=proj_name,
                methodology="5x5 Likelihood x Impact Risk Scoring + NIST AI RMF 1.0 / EU AI Act Mapping",
                summary_metrics=[
                    ("Total Risks Assessed", str(len(risks))),
                    ("High/Critical Risks", str(sum(1 for r in risks if r["severity"] in ("High", "Critical")))),
                    ("Mitigated/Closed Risks", str(sum(1 for r in risks if r["mitigation_status"] in ("Mitigated", "Closed")))),
                    ("Audit Events Logged", str(len(audits))),
                ],
                table_headers=["Risk Title", "Principle", "Inherent", "Severity", "Status"],
                table_rows=[[r["risk_title"], r["principle"], r["inherent_score"], r["severity"], r["mitigation_status"]] for r in risks],
                limitations="This engineering report documents internal risk assessments and audit logs; it does not constitute legal certification.",
                review_status="Analyst Reviewed",
                redact_pii=True,
            )
            st.download_button(
                "Download Governance Report (PDF, PII-Redacted)",
                data=pdf_bytes,
                file_name="mass_lab_governance_report.pdf",
                mime="application/pdf",
                width="stretch",
            )
