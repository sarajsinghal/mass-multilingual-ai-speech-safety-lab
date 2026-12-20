"""Workspace 2: Language Quality Studio (Code-Switching, NER, Classification, Similarity)."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from mass_lab.db.database import execute_write, fetch_all, log_audit_event, new_id, utc_now_iso
from mass_lab.engines.nlp_engine import (
    analyze_code_switching,
    classify_multilingual_text,
    compute_semantic_similarity,
    detect_linguistic_errors,
    evaluate_classification,
    evaluate_ner,
    extract_entities_rule_based,
    normalize_multilingual_text,
    split_multilingual_sentences,
)
from mass_lab.providers.registry import check_transformers_status
from mass_lab.ui.components import render_page_header

project_id = st.session_state.get("active_project_id", "proj_demo_mass_01")
render_page_header(
    "Language Quality Studio",
    subtitle="Hindi-English Code-Switching, Unicode Preservation, NER, Classification & Semantic Similarity",
)

tf_status = check_transformers_status()
st.caption(
    f"NLP Execution Mode: **Rule-based + Classical ML (TF-IDF + LogReg)** active · "
    f"Transformer NLP (`transformers`): {'Available (lazy)' if tf_status.available else 'Not installed (using classical/rule baseline)'}"
)

tab_annotate, tab_eval, tab_sim = st.tabs(
    ["Text Annotation & NER", "NLP Evaluation (P/R/F1)", "Semantic Similarity"]
)

with tab_annotate:
    with st.container(border=True):
        st.subheader("Multilingual Text Input & Annotation")
        up_txt = st.file_uploader("Optional: upload .txt file (UTF-8)", type=["txt"], key="lq_txt_upload")
        default_sample = "मेरा ऑर्डर ORD-4421 अभी तक नही आया है, Rahul को Delhi में ₹500 refund चाहिए।"
        if up_txt is not None:
            try:
                default_sample = up_txt.getvalue().decode("utf-8")[:4000]
            except UnicodeDecodeError:
                st.error("File must be valid UTF-8 text.")

        raw_text = st.text_area("Input text (Hindi, English, or Hinglish)", value=default_sample, height=100, key="lq_raw_text")

        if st.button("Analyze Text", type="primary", key="lq_analyze_btn"):
            norm_res = normalize_multilingual_text(raw_text)
            sents = split_multilingual_sentences(raw_text)
            cs = analyze_code_switching(norm_res["normalized_text"])
            ents = extract_entities_rule_based(norm_res["normalized_text"])
            clf = classify_multilingual_text(norm_res["normalized_text"])
            errors = detect_linguistic_errors(norm_res["normalized_text"])

            st.session_state["lq_last_analysis"] = {
                "norm": norm_res,
                "sents": sents,
                "cs": cs,
                "ents": ents,
                "clf": clf,
                "errors": errors,
            }

        analysis = st.session_state.get("lq_last_analysis")
        if analysis:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Primary Language", analysis["cs"]["primary_language"].split(" ")[0])
            c2.metric("Code-Switch Index", f"{analysis['cs']['code_switch_index']:.2f}")
            c3.metric("Predicted Intent", analysis["clf"]["intent"])
            c4.metric("Sentiment", analysis["clf"]["sentiment"])

            st.markdown("**Original vs Normalized Text (Unicode NFC, non-destructive)**")
            st.code(
                f"Original  : {analysis['norm']['original_text']}\nNormalized: {analysis['norm']['normalized_text']}",
                language="text",
            )

            col_tok, col_ent = st.columns(2)
            with col_tok:
                st.markdown("**Token-level Code-Switching Tags**")
                st.dataframe(
                    pd.DataFrame(analysis["cs"]["token_tags"]),
                    width="stretch",
                    hide_index=True,
                    height=200,
                    alt="Token-level language tags",
                )
            with col_ent:
                st.markdown("**Extracted Entities (Rule + Gazetteer)**")
                if analysis["ents"]:
                    st.dataframe(
                        pd.DataFrame(analysis["ents"])[["text", "label", "confidence", "source"]],
                        width="stretch",
                        hide_index=True,
                        height=200,
                        alt="Extracted named entities",
                    )
                else:
                    st.info("No named entities detected.")

            if analysis["errors"]:
                st.markdown("**Linguistic Quality Findings**")
                st.dataframe(
                    pd.DataFrame(analysis["errors"]),
                    width="stretch",
                    hide_index=True,
                    alt="Detected Hindi-English linguistic issues",
                )

            st.divider()
            st.markdown("**Human Correction & Save**")
            corr_text = st.text_input(
                "Corrected rewrite (optional)",
                value=analysis["norm"]["normalized_text"],
                key="lq_corr_input",
            )
            rev_status = st.selectbox(
                "Review status",
                ["Approved", "Pending Review", "Needs Revision"],
                key="lq_rev_status",
            )
            if st.button("Save Annotation to Database", key="lq_save_ann_btn"):
                aid = new_id("ann")
                top_err = analysis["errors"][0] if analysis["errors"] else {"error_type": "None", "severity": "None"}
                execute_write(
                    """
                    INSERT INTO language_annotations
                    (id, project_id, original_text, normalized_text, corrected_text, primary_language, code_switched, code_switch_index, sentiment, intent, error_type, error_severity, entities_json, token_tags_json, processing_mode, review_status, created_at, is_demo)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0);
                    """,
                    (
                        aid,
                        project_id,
                        analysis["norm"]["original_text"],
                        analysis["norm"]["normalized_text"],
                        corr_text,
                        analysis["cs"]["primary_language"],
                        1 if analysis["cs"]["code_switched"] else 0,
                        analysis["cs"]["code_switch_index"],
                        analysis["clf"]["sentiment"],
                        analysis["clf"]["intent"],
                        top_err["error_type"],
                        top_err["severity"],
                        json.dumps(analysis["ents"], ensure_ascii=False),
                        json.dumps(analysis["cs"]["token_tags"], ensure_ascii=False),
                        analysis["clf"]["model_type"],
                        rev_status,
                        utc_now_iso(),
                    ),
                )
                log_audit_event(
                    "Language Quality Studio",
                    "Annotation Saved",
                    f"Saved {analysis['cs']['primary_language']} annotation ({rev_status})",
                    project_id=project_id,
                )
                st.success(f"Saved annotation `{aid}`.")

    with st.container(border=True):
        st.markdown("**Annotation History**")
        rows = fetch_all(
            "SELECT original_text, primary_language, code_switch_index, intent, sentiment, error_severity, review_status, is_demo FROM language_annotations WHERE project_id = ? ORDER BY created_at DESC;",
            (project_id,),
        )
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, alt="Language annotation history")

with tab_eval:
    with st.container(border=True):
        st.subheader("Entity-Level NER & Classification Evaluation")
        col_ner, col_clf = st.columns(2, gap="medium")

        with col_ner:
            st.markdown("**1. Entity-Level Precision / Recall / F1**")
            ner_text = st.text_input(
                "Evaluation sentence",
                value="Rahul booked a flight to Mumbai via Indigo for ₹4500 on 12/05/2026.",
                key="ner_eval_text",
            )
            ref_ents_raw = st.text_area(
                "Reference entities (JSON list of {text, label})",
                value='[{"text": "Rahul", "label": "PERSON"}, {"text": "Mumbai", "label": "LOC"}, {"text": "₹4500", "label": "MONEY"}, {"text": "12/05/2026", "label": "DATE"}]',
                height=100,
                key="ner_ref_json",
            )
            if st.button("Evaluate NER", key="eval_ner_btn"):
                try:
                    ref_ents = json.loads(ref_ents_raw)
                    pred_ents = extract_entities_rule_based(ner_text)
                    scores = evaluate_ner(ref_ents, pred_ents)
                    n1, n2, n3 = st.columns(3)
                    n1.metric("Precision", f"{scores['precision']:.2f}")
                    n2.metric("Recall", f"{scores['recall']:.2f}")
                    n3.metric("F1 Score", f"{scores['f1']:.2f}")
                    execute_write(
                        """
                        INSERT INTO nlp_evaluations
                        (id, project_id, task_type, model_name, dataset_name, precision_score, recall_score, f1_score, accuracy_score, similarity_score, details_json, methodology, created_at, is_demo)
                        VALUES (?, ?, 'Named Entity Recognition', 'Rule + Gazetteer', 'Interactive NER Check', ?, ?, ?, NULL, NULL, ?, 'Exact (text, label) entity match', ?, 0);
                        """,
                        (new_id("nlp"), project_id, scores["precision"], scores["recall"], scores["f1"], json.dumps(scores), utc_now_iso()),
                    )
                except Exception as exc:
                    st.error(f"Invalid reference JSON: {exc}")

        with col_clf:
            st.markdown("**2. Intent Classification Evaluation**")
            samples_raw = st.text_area(
                "Batch samples (`text | true_intent` per line)",
                value=(
                    "मेरा ऑर्डर अभी तक नहीं आया | Complaint\n"
                    "Please help me reset my password | Request for Assistance\n"
                    "Thank you so much for fast support | Appreciation\n"
                    "What is the status of my KYC? | Information Request"
                ),
                height=135,
                key="clf_batch_input",
            )
            if st.button("Evaluate Intent Classifier", key="eval_clf_btn"):
                y_true, y_pred = [], []
                for line in samples_raw.splitlines():
                    if "|" in line:
                        txt, lbl = line.split("|", 1)
                        y_true.append(lbl.strip())
                        y_pred.append(classify_multilingual_text(txt.strip())["intent"])
                if y_true:
                    res = evaluate_classification(y_true, y_pred)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Accuracy", f"{res['accuracy']:.2f}")
                    m2.metric("Macro P", f"{res['precision']:.2f}")
                    m3.metric("Macro F1", f"{res['f1']:.2f}")
                    cm_df = pd.DataFrame(res["confusion_matrix"], index=res["labels"], columns=res["labels"])
                    st.dataframe(cm_df, width="stretch", alt="Intent classification confusion matrix")

with tab_sim:
    with st.container(border=True):
        st.subheader("Multilingual Semantic Similarity")
        s1 = st.text_area("Text A", value="मेरा रिफंड अभी तक नहीं आया है, कृपया जांच करें।", height=80, key="sim_a")
        s2 = st.text_area("Text B", value="मेरा रिफंड अभी तक नहीं मिला, कृपया स्टेटस बताएं।", height=80, key="sim_b")
        if st.button("Compute Similarity", type="primary", key="sim_btn"):
            sim = compute_semantic_similarity(s1, s2)
            c1, c2, c3 = st.columns(3)
            c1.metric("Combined Score", f"{sim['combined_score']:.3f}")
            c2.metric("Char-Ngram Cosine", f"{sim['cosine_similarity']:.3f}")
            c3.metric("Lexical Jaccard", f"{sim['jaccard_overlap']:.3f}")
            st.caption(f"Methodology: {sim['method']}")
