"""Workspace 6: Evaluation Centre (Cross-Workspace Model Comparisons, Trends & Exports)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mass_lab.db.database import fetch_all
from mass_lab.engines.privacy_engine import compute_guardrail_metrics
from mass_lab.reporting.exporter import export_evaluation_pdf, export_records_to_csv
from mass_lab.ui.components import render_page_header, render_purple_stacked_bar_chart

project_id = st.session_state.get("active_project_id", "proj_demo_mass_01")
proj_rows = fetch_all("SELECT name FROM projects WHERE id = ?;", (project_id,))
proj_name = proj_rows[0]["name"] if proj_rows else project_id

render_page_header(
    "Evaluation Centre",
    subtitle="Unified Speech, NLP, Safety & Guardrail Model Comparisons with Methodology & Exports",
)

speech_rows = fetch_all("SELECT * FROM speech_evaluations WHERE project_id = ? ORDER BY created_at DESC;", (project_id,))
nlp_rows = fetch_all("SELECT * FROM nlp_evaluations WHERE project_id = ? ORDER BY created_at DESC;", (project_id,))
safety_rows = fetch_all("SELECT * FROM safety_evaluations WHERE project_id = ? ORDER BY created_at DESC;", (project_id,))
gr_rows = fetch_all("SELECT * FROM guardrail_evaluations WHERE project_id = ? ORDER BY created_at DESC;", (project_id,))

st.info(
    "**Methodology Notice:** Speech (WER/CER), NLP (Precision/Recall/F1), Safety (Verdict Rate), and Guardrail (FP/FN) "
    "metrics are reported separately with their own evaluation methodologies — unrelated metrics are never combined into an arbitrary composite score."
)

# Filters
with st.container(border=True):
    f1, f2 = st.columns(2)
    lang_filter = f1.multiselect(
        "Filter Speech by language mode",
        options=sorted(list({r["language_mode"] for r in speech_rows})) if speech_rows else [],
        default=sorted(list({r["language_mode"] for r in speech_rows})) if speech_rows else [],
        key="ec_lang_filter",
    )
    model_filter = f2.text_input("Filter by model name (substring)", value="", key="ec_model_filter").strip().lower()

filtered_speech = [
    r
    for r in speech_rows
    if (not lang_filter or r["language_mode"] in lang_filter)
    and (not model_filter or model_filter in r["model_name"].lower())
]

col_sp, col_nlp = st.columns(2, gap="medium")
with col_sp:
    with st.container(border=True):
        st.subheader("Speech ASR Model Comparison (WER & CER)")
        if filtered_speech:
            sp_df = pd.DataFrame(filtered_speech)
            chart_df = sp_df.melt(
                id_vars=["model_name"],
                value_vars=["wer", "cer"],
                var_name="Metric",
                value_name="ErrorRate",
            )
            render_purple_stacked_bar_chart(
                chart_df,
                x_col="model_name",
                y_col="ErrorRate",
                color_col="Metric",
                alt_text="WER and CER comparison across speech models",
            )
            st.dataframe(
                sp_df[["model_name", "dataset_name", "language_mode", "wer", "cer", "der"]],
                width="stretch",
                hide_index=True,
                alt="Filtered speech evaluation comparison table",
            )
        else:
            st.info("No matching speech evaluations.")

with col_nlp:
    with st.container(border=True):
        st.subheader("Language Quality & NLP Comparison")
        if nlp_rows:
            nlp_df = pd.DataFrame(nlp_rows)
            st.dataframe(
                nlp_df[["task_type", "model_name", "dataset_name", "precision_score", "recall_score", "f1_score", "similarity_score"]],
                width="stretch",
                hide_index=True,
                alt="NLP model evaluation comparison",
            )
        else:
            st.info("No NLP evaluations recorded yet.")

col_sf, col_gr = st.columns(2, gap="medium")
with col_sf:
    with st.container(border=True):
        st.subheader("Safety Model Comparison")
        if safety_rows:
            sf_df = pd.DataFrame(safety_rows)
            summary = sf_df.groupby(["model_name", "verdict"]).size().reset_index(name="Count")
            render_purple_stacked_bar_chart(
                summary,
                x_col="model_name",
                y_col="Count",
                color_col="verdict",
                alt_text="Safety verdicts by model",
            )
        else:
            st.info("No safety evaluations recorded.")

with col_gr:
    with st.container(border=True):
        st.subheader("Guardrail Enforcement Performance")
        if gr_rows:
            gm = compute_guardrail_metrics(gr_rows)
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Precision", f"{gm['precision']:.2f}")
            g2.metric("Recall", f"{gm['recall']:.2f}")
            g3.metric("FPR", f"{gm['fpr']*100:.1f}%")
            g4.metric("FNR", f"{gm['fnr']*100:.1f}%")
        else:
            st.info("No guardrail evaluations recorded.")

with st.container(border=True):
    st.subheader("Export Consolidated Evaluation Report")
    ex1, ex2 = st.columns(2)
    with ex1:
        st.download_button(
            "Export Speech Results (CSV)",
            data=export_records_to_csv(filtered_speech, redact_pii=True),
            file_name="mass_lab_speech_evaluations.csv",
            mime="text/csv",
            width="stretch",
        )
    with ex2:
        avg_wer = sum(r["wer"] for r in filtered_speech) / len(filtered_speech) if filtered_speech else 0.0
        safe_rate = (
            sum(1 for r in safety_rows if r["verdict"] == "Safe") / len(safety_rows)
            if safety_rows
            else 0.0
        )
        pdf_data = export_evaluation_pdf(
            title="Consolidated Evaluation Centre Report",
            project_name=proj_name,
            methodology="Speech: Exact Levenshtein WER/CER | NLP: Macro P/R/F1 | Safety: Heuristic + Human Review | Guardrails: TP/FP/TN/FN",
            summary_metrics=[
                ("Speech Runs Evaluated", str(len(filtered_speech))),
                ("Average Speech WER", f"{avg_wer * 100:.2f}%"),
                ("NLP Benchmarks", str(len(nlp_rows))),
                ("Safety Probes Executed", f"{len(safety_rows)} (Safe rate: {safe_rate*100:.1f}%)"),
            ],
            table_headers=["Model", "Dataset", "Language", "WER", "CER"],
            table_rows=[[r["model_name"], r["dataset_name"], r["language_mode"], r["wer"], r["cer"]] for r in filtered_speech],
            limitations="Synthetic demo records are included when viewing the Demo project. Paid/local ASR & LLM providers are optional.",
            redact_pii=True,
        )
        st.download_button(
            "Export Executive Summary (PDF)",
            data=pdf_data,
            file_name="mass_lab_evaluation_report.pdf",
            mime="application/pdf",
            width="stretch",
        )
