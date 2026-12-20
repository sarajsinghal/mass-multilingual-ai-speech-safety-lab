"""Documentation & Interactive 28-Skill Coverage Matrix."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mass_lab.data.skills_matrix import SKILL_COVERAGE_ROWS
from mass_lab.ui.components import render_page_header

render_page_header(
    "Documentation & Skill Coverage",
    subtitle="28-Skill Verification Matrix, Reference Project Notes & Operational Guides",
)

df_skills = pd.DataFrame(SKILL_COVERAGE_ROWS)

c1, c2, c3 = st.columns(3)
c1.metric("Total Allocated Skills", str(len(df_skills)))
c2.metric("Implemented & Tested", str(int((df_skills["status"] == "Implemented and tested").sum())))
c3.metric("Implemented, Partially Tested", str(int((df_skills["status"] == "Implemented, partially tested").sum())))

with st.container(border=True):
    st.subheader("28-Skill Coverage Matrix")
    dom_filter = st.multiselect(
        "Filter by domain",
        options=["Safety & Governance", "Speech & NLP"],
        default=["Safety & Governance", "Speech & NLP"],
        key="doc_dom_filter",
    )
    filtered = df_skills[df_skills["domain"].isin(dom_filter)]
    st.dataframe(
        filtered[["num", "skill", "domain", "workspace", "status", "module", "verification", "limitations"]],
        width="stretch",
        hide_index=True,
        height=460,
        alt="28-skill coverage matrix",
    )

with st.container(border=True):
    st.subheader("Reference Projects Inspected")
    st.markdown(
        """
- **Hindi-English Text Annotation (`Expanded_Hindi_English_Linguistic_Annotation_Project`)**: Inspected and reused the Hinglish linguistic error taxonomy (spelling/nasalization, gender agreement, register/politeness, nonstandard case marking) and non-destructive Hindi Unicode annotation principles.
- **Speech Intelligence Lab, LLM Safety Lab, AI Governance Auditor**: Not present on the local filesystem during development; documented as unavailable sources. All Speech, Safety, Privacy, and Governance modules in MASS Lab were engineered cleanly from scratch.
        """
    )
