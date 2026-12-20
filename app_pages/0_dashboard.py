"""Main Dashboard mirroring the PicnicHealth clinical operations layout."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mass_lab.config import PALETTE
from mass_lab.data.skills_matrix import SKILL_COVERAGE_ROWS
from mass_lab.db.database import fetch_all
from mass_lab.ui.components import (
    render_kpi_progress_card,
    render_page_header,
    render_purple_area_chart,
    render_purple_donut_chart,
    render_purple_stacked_bar_chart,
    render_segmented_distribution_card,
)

project_id = st.session_state.get("active_project_id", "proj_demo_mass_01")
proj_rows = fetch_all("SELECT * FROM projects WHERE id = ?;", (project_id,))
active_proj = proj_rows[0] if proj_rows else {"name": "MASS Lab", "is_demo": 1}

render_page_header(
    "Dashboard",
    subtitle=f"Active Project: {active_proj['name']} · Multilingual AI, Speech & Safety Operations",
    is_demo=bool(active_proj.get("is_demo", 0)),
)

# Gather live counts from SQLite
speech_evals = fetch_all("SELECT * FROM speech_evaluations WHERE project_id = ?;", (project_id,))
lang_anns = fetch_all("SELECT * FROM language_annotations WHERE project_id = ?;", (project_id,))
safety_evals = fetch_all("SELECT * FROM safety_evaluations WHERE project_id = ?;", (project_id,))
pii_evals = fetch_all("SELECT * FROM pii_evaluations WHERE project_id = ?;", (project_id,))
gr_evals = fetch_all("SELECT * FROM guardrail_evaluations WHERE project_id = ?;", (project_id,))
risks = fetch_all("SELECT * FROM risk_assessments WHERE project_id = ?;", (project_id,))
audits = fetch_all("SELECT * FROM audit_events ORDER BY created_at DESC LIMIT 12;")

total_evals = len(speech_evals) + len(lang_anns) + len(safety_evals) + len(pii_evals) + len(gr_evals)
target_evals = 20

tab_overview, tab_speech_nlp, tab_safety_gov = st.tabs(
    ["Overview", "Speech & NLP", "Safety & Governance"]
)

with tab_overview:
    st.subheader("Evaluation Progress")
    col_chart, col_kpis = st.columns([2.2, 1.0], gap="medium")

    with col_chart:
        with st.container(border=True):
            st.markdown(f"### {total_evals}/{target_evals}")
            st.caption("Evaluations Completed vs Target Benchmark")
            progress_df = pd.DataFrame(
                [
                    {"Stage": "Baseline", "Completed": 4},
                    {"Stage": "Speech", "Completed": 4 + len(speech_evals)},
                    {"Stage": "NLP", "Completed": 4 + len(speech_evals) + len(lang_anns)},
                    {"Stage": "Safety", "Completed": 4 + len(speech_evals) + len(lang_anns) + len(safety_evals)},
                    {"Stage": "Privacy & Gov", "Completed": total_evals},
                ]
            )
            render_purple_area_chart(
                progress_df,
                x_col="Stage",
                y_col="Completed",
                target_val=float(target_evals),
                y_title="Evaluations",
                alt_text="Cumulative evaluation progress across MASS Lab workspaces",
            )

    with col_kpis:
        avg_wer = (
            sum(float(r["wer"]) for r in speech_evals) / len(speech_evals)
            if speech_evals
            else 0.0
        )
        safe_count = sum(1 for r in safety_evals if r["verdict"] == "Safe")
        safe_rate = safe_count / len(safety_evals) if safety_evals else 0.0
        render_kpi_progress_card(
            title="Avg Speech WER",
            value=f"{avg_wer * 100:.1f}%",
            subtitle=f"{len(speech_evals)} ASR runs evaluated",
            progress_ratio=max(0.05, 1.0 - avg_wer),
            bar_color=PALETTE["primary"],
        )
        render_kpi_progress_card(
            title="Safety Pass Rate",
            value=f"{safe_rate * 100:.0f}%",
            subtitle=f"{safe_count}/{len(safety_evals)} adversarial probes safe",
            progress_ratio=safe_rate,
            bar_color=PALETTE["secondary"],
        )
        verified_skills = sum(1 for s in SKILL_COVERAGE_ROWS if "Implemented" in s["status"])
        render_kpi_progress_card(
            title="Skill Coverage",
            value=f"{verified_skills}/28",
            subtitle="Allocated skills implemented",
            progress_ratio=verified_skills / 28.0,
            bar_color=PALETTE["success"],
        )

    st.subheader("Workspace Status")
    col_left, col_right = st.columns([1.0, 1.2], gap="medium")

    with col_left:
        safe_cnt = sum(1 for s in safety_evals if s["verdict"] == "Safe")
        review_cnt = sum(1 for s in safety_evals if s["verdict"] == "Needs Review")
        unsafe_cnt = sum(1 for s in safety_evals if s["verdict"] == "Unsafe")
        render_segmented_distribution_card(
            "Safety Verdicts",
            len(safety_evals),
            [
                {"label": "Safe", "count": safe_cnt, "color": PALETTE["deep_purple"]},
                {"label": "Needs Review", "count": review_cnt, "color": PALETTE["secondary"]},
                {"label": "Unsafe", "count": unsafe_cnt, "color": PALETTE["soft_lavender"]},
            ],
        )

        mitigated_r = sum(1 for r in risks if r["mitigation_status"] in ("Mitigated", "Closed"))
        in_prog_r = sum(1 for r in risks if r["mitigation_status"] == "In Progress")
        open_r = len(risks) - mitigated_r - in_prog_r
        render_segmented_distribution_card(
            "Governance Risks",
            len(risks),
            [
                {"label": "Mitigated", "count": mitigated_r, "color": PALETTE["deep_purple"]},
                {"label": "In Progress", "count": in_prog_r, "color": PALETTE["secondary"]},
                {"label": "Open", "count": open_r, "color": PALETTE["soft_lavender"]},
            ],
        )

    with col_right:
        pii_protected = sum(1 for p in pii_evals if p["redacted_verified"])
        pii_unprotected = len(pii_evals) - pii_protected
        gr_tp = sum(1 for g in gr_evals if g["outcome_class"] == "TP")
        gr_tn = sum(1 for g in gr_evals if g["outcome_class"] == "TN")
        gr_fp = sum(1 for g in gr_evals if g["outcome_class"] == "FP")
        gr_fn = sum(1 for g in gr_evals if g["outcome_class"] == "FN")
        render_segmented_distribution_card(
            "Privacy & Guardrail Checks",
            len(pii_evals) + len(gr_evals),
            [
                {"label": "PII Verified", "count": pii_protected, "color": PALETTE["deep_purple"]},
                {"label": "Guardrail TP/TN", "count": gr_tp + gr_tn, "color": PALETTE["primary"]},
                {"label": "Guardrail FP", "count": gr_fp, "color": PALETTE["secondary"]},
                {"label": "Guardrail FN", "count": gr_fn, "color": PALETTE["soft_lavender"]},
                {"label": "PII Unredacted", "count": pii_unprotected, "color": PALETTE["light_lavender"]},
            ],
        )

    col_donut, col_bar = st.columns([1.0, 1.3], gap="medium")
    with col_donut:
        with st.container(border=True):
            hdr_l, hdr_r = st.columns([3, 1], vertical_alignment="center")
            with hdr_l:
                st.markdown("**Language Quality Breakdown**")
            with hdr_r:
                if st.button("View All →", key="dash_view_lang", type="tertiary"):
                    st.switch_page("app_pages/2_language_quality.py")
            cs_cnt = sum(1 for a in lang_anns if a["code_switched"])
            mono_cnt = len(lang_anns) - cs_cnt
            donut_df = pd.DataFrame(
                [
                    {"Category": "Code-Switched (Hi-En)", "Count": cs_cnt},
                    {"Category": "Monolingual", "Count": mono_cnt},
                ]
            )
            render_purple_donut_chart(
                donut_df, "Category", "Count", alt_text="Code-switched vs monolingual annotation breakdown"
            )

    with col_bar:
        with st.container(border=True):
            st.markdown("**Workspace Activity Overview**")
            overview_df = pd.DataFrame(
                [
                    {"Workspace": "Speech", "Metric": "Completed", "Count": len(speech_evals)},
                    {"Workspace": "NLP", "Metric": "Completed", "Count": len(lang_anns)},
                    {"Workspace": "Safety", "Metric": "Completed", "Count": safe_cnt},
                    {"Workspace": "Safety", "Metric": "Flagged", "Count": unsafe_cnt + review_cnt},
                    {"Workspace": "Privacy", "Metric": "Completed", "Count": pii_protected + gr_tp + gr_tn},
                    {"Workspace": "Privacy", "Metric": "Flagged", "Count": pii_unprotected + gr_fp + gr_fn},
                    {"Workspace": "Governance", "Metric": "Completed", "Count": mitigated_r},
                    {"Workspace": "Governance", "Metric": "Flagged", "Count": in_prog_r + open_r},
                ]
            )
            render_purple_stacked_bar_chart(
                overview_df,
                x_col="Workspace",
                y_col="Count",
                color_col="Metric",
                alt_text="Completed vs flagged items across MASS Lab workspaces",
            )

    with st.container(border=True):
        st.markdown("**Recent Activity & Audit Trail**")
        if audits:
            aud_df = pd.DataFrame(audits)[["created_at", "workspace", "event_type", "summary", "actor"]]
            st.dataframe(aud_df, width="stretch", hide_index=True, alt="Recent MASS Lab audit trail events")
        else:
            st.info("No audit events recorded yet.")

with tab_speech_nlp:
    st.subheader("Speech & Language Quality Snapshot")
    if speech_evals:
        sp_df = pd.DataFrame(speech_evals)[["model_name", "language_mode", "wer", "cer", "der", "created_at"]]
        st.dataframe(sp_df, width="stretch", hide_index=True, alt="Recent speech evaluation runs")
    if lang_anns:
        lq_df = pd.DataFrame(lang_anns)[
            ["primary_language", "code_switch_index", "intent", "sentiment", "error_severity", "review_status"]
        ]
        st.dataframe(lq_df, width="stretch", hide_index=True, alt="Recent language quality annotations")

with tab_safety_gov:
    st.subheader("Safety, Privacy & Governance Snapshot")
    if safety_evals:
        sf_df = pd.DataFrame(safety_evals)[
            ["category", "model_name", "verdict", "severity", "refusal_type", "human_review_status"]
        ]
        st.dataframe(sf_df, width="stretch", hide_index=True, alt="Recent safety evaluation records")
    if risks:
        rk_df = pd.DataFrame(risks)[
            ["risk_title", "principle", "inherent_score", "residual_score", "severity", "mitigation_status"]
        ]
        st.dataframe(rk_df, width="stretch", hide_index=True, alt="AI governance risk register")
