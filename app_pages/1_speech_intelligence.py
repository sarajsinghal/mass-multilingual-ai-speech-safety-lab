"""Workspace 1: Speech Intelligence (ASR, VAD Segmentation, Diarisation, Alignment & WER/CER)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from mass_lab.config import AUDIO_UPLOAD_DIR, PALETTE, SUPPORTED_AUDIO_EXTENSIONS
from mass_lab.db.database import execute_write, fetch_all, log_audit_event, new_id, utc_now_iso
from mass_lab.engines.speech_engine import (
    align_transcript_to_segments,
    compute_diarisation_error_rate,
    compute_timestamp_alignment_error,
    diarise_segments,
    evaluate_transcript,
    segment_wav_audio,
    validate_and_inspect_audio,
)
from mass_lab.providers.registry import (
    check_local_whisper_status,
    check_openai_compatible_status,
    transcribe_audio_with_provider,
)
from mass_lab.ui.components import render_page_header

project_id = st.session_state.get("active_project_id", "proj_demo_mass_01")
render_page_header(
    "Speech Intelligence",
    subtitle="Hindi, English & Hinglish Audio Analysis, Segmentation, Diarisation, Alignment & WER/CER",
)

tab_audio, tab_asr, tab_eval = st.tabs(
    ["Audio Management & Diarisation", "ASR & Transcript Alignment", "WER / CER Evaluation"]
)

with tab_audio:
    col_up, col_hist = st.columns([1.2, 1.0], gap="medium")
    with col_up:
        with st.container(border=True):
            st.subheader("Upload & Validate Audio")
            uploaded = st.file_uploader(
                "Upload audio file (.wav recommended for local VAD & diarisation)",
                type=[ext.lstrip(".") for ext in SUPPORTED_AUDIO_EXTENSIONS],
                key="speech_audio_uploader",
            )
            lang_hint = st.selectbox(
                "Language hint",
                ["hi-en (Code-Switched)", "hi (Hindi)", "en (English)"],
                key="speech_lang_hint",
            )
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                val = validate_and_inspect_audio(uploaded.name, raw_bytes)
                if not val.valid:
                    st.error(val.error or "Invalid audio file.")
                else:
                    st.success(f"Validated {val.safe_filename} ({val.file_size_bytes:,} bytes)")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Duration", f"{val.duration_sec or 0:.2f} s")
                    m2.metric("Sample Rate", f"{val.sample_rate_hz or 'N/A'} Hz")
                    m3.metric("Channels", str(val.channels or "N/A"))
                    st.caption(val.notes)
                    if val.waveform_preview:
                        wf_df = pd.DataFrame(
                            {"Frame": list(range(len(val.waveform_preview))), "Amplitude": val.waveform_preview}
                        )
                        st.area_chart(
                            wf_df,
                            x="Frame",
                            y="Amplitude",
                            color=PALETTE["primary"],
                            height=140,
                            alt="Uploaded audio amplitude envelope",
                        )
                    if st.button("Save Audio to Project", type="primary", key="save_audio_btn"):
                        dest = AUDIO_UPLOAD_DIR / f"{new_id('aud')}_{val.safe_filename}"
                        dest.write_bytes(raw_bytes)
                        aid = new_id("aud")
                        execute_write(
                            """
                            INSERT INTO audio_files
                            (id, project_id, filename, file_path, file_format, file_size_bytes, duration_sec, sample_rate_hz, channels, language_hint, uploaded_at, is_demo)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0);
                            """,
                            (
                                aid,
                                project_id,
                                val.safe_filename,
                                str(dest),
                                val.file_format,
                                val.file_size_bytes,
                                val.duration_sec,
                                val.sample_rate_hz,
                                val.channels,
                                lang_hint,
                                utc_now_iso(),
                            ),
                        )
                        log_audit_event(
                            "Speech Intelligence",
                            "Audio Upload",
                            f"Uploaded and validated {val.safe_filename}",
                            project_id=project_id,
                        )
                        st.toast("Audio saved to project.")
                        st.rerun()

    with col_hist:
        with st.container(border=True):
            st.subheader("Audio Library & Playback")
            audio_rows = fetch_all(
                "SELECT * FROM audio_files WHERE project_id = ? ORDER BY uploaded_at DESC;",
                (project_id,),
            )
            if not audio_rows:
                st.info("No audio files in this project yet.")
            else:
                audio_map = {a["id"]: a for a in audio_rows}
                sel_aid = st.selectbox(
                    "Select audio file",
                    options=list(audio_map.keys()),
                    format_func=lambda x: f"{audio_map[x]['filename']} ({'Demo' if audio_map[x]['is_demo'] else 'User'})",
                    key="speech_selected_audio",
                )
                sel_audio = audio_map[sel_aid]
                apath = Path(sel_audio["file_path"])
                if apath.exists():
                    st.audio(str(apath))
                    if sel_audio["file_format"] == ".wav":
                        c1, c2 = st.columns(2)
                        max_spk = c1.slider("Max speakers (diarisation)", 1, 4, 2, key="speech_max_spk")
                        min_sil = c2.slider("Min silence gap (s)", 0.15, 1.0, 0.35, 0.05, key="speech_min_sil")
                        if st.button("Run VAD Segmentation & Diarisation", key="run_vad_btn"):
                            segs = segment_wav_audio(apath, min_silence_sec=min_sil)
                            diarised = diarise_segments(segs, max_speakers=max_spk)
                            st.session_state["last_diarised_segments"] = diarised
                            st.session_state["last_diarised_audio_id"] = sel_aid
                else:
                    st.warning("Audio file path is missing on disk.")

    if "last_diarised_segments" in st.session_state:
        with st.container(border=True):
            st.markdown("**Acoustic Segmentation & Speaker Diarisation Output**")
            seg_df = pd.DataFrame(st.session_state["last_diarised_segments"])
            st.dataframe(seg_df, width="stretch", hide_index=True, alt="Segmented speaker turns")

with tab_asr:
    with st.container(border=True):
        st.subheader("Automatic Speech Recognition & Manual Transcript Alignment")
        whisper_local = check_local_whisper_status()
        openai_asr = check_openai_compatible_status()

        p_col1, p_col2 = st.columns(2)
        p_col1.info(
            f"**Local Whisper:** {'Available' if whisper_local.available else 'Unavailable'} — {whisper_local.details}"
        )
        p_col2.info(
            f"**OpenAI ASR:** {'Available' if openai_asr.available else 'Unavailable'} — {openai_asr.details}"
        )

        audio_rows = fetch_all(
            "SELECT * FROM audio_files WHERE project_id = ? ORDER BY uploaded_at DESC;", (project_id,)
        )
        if audio_rows:
            amap = {a["id"]: a for a in audio_rows}
            asr_aid = st.selectbox(
                "Target audio",
                options=list(amap.keys()),
                format_func=lambda x: amap[x]["filename"],
                key="asr_target_audio",
            )
            prov_choice = st.selectbox(
                "ASR provider",
                ["Manual Transcript (No ASR Call)", whisper_local.name, openai_asr.name],
                key="asr_provider_choice",
            )
            lang_mode = st.selectbox(
                "Language mode",
                ["Hindi-English Code-Switched", "Hindi", "English"],
                key="asr_lang_mode",
            )

            if prov_choice != "Manual Transcript (No ASR Call)":
                if st.button("Run ASR Transcription", type="primary", key="run_asr_btn"):
                    lang_code = "hi" if lang_mode == "Hindi" else ("en" if lang_mode == "English" else None)
                    res = transcribe_audio_with_provider(
                        Path(amap[asr_aid]["file_path"]),
                        provider=prov_choice,
                        model_name="tiny" if "Whisper" in prov_choice else "whisper-1",
                        language=lang_code,
                    )
                    if res.get("ok"):
                        st.session_state["asr_hyp_draft"] = res["text"]
                        st.success(f"Transcribed with {res['provider']} ({res['model']}).")
                    else:
                        st.warning(res.get("error", "ASR provider unavailable."))

            default_hyp = st.session_state.get(
                "asr_hyp_draft",
                "Namaste mera order ORD-4421 abhi tak deliver nahi hua hai please check status",
            )
            hyp_edit = st.text_area("Predicted / editable transcript", value=default_hyp, height=90, key="asr_hyp_edit")
            ref_edit = st.text_area(
                "Reference transcript (ground truth)",
                value="Namaste mera order ORD-4421 abhi tak deliver nahi hua hai please check status",
                height=90,
                key="asr_ref_edit",
            )

            if st.button("Align Transcript to Segments & Save Job", key="align_save_job_btn"):
                apath = Path(amap[asr_aid]["file_path"])
                segs = (
                    diarise_segments(segment_wav_audio(apath))
                    if apath.exists() and amap[asr_aid]["file_format"] == ".wav"
                    else [{"segment_index": 0, "speaker_label": "Speaker A", "start_sec": 0.0, "end_sec": float(amap[asr_aid]["duration_sec"] or 5.0), "duration_sec": float(amap[asr_aid]["duration_sec"] or 5.0)}]
                )
                aligned = align_transcript_to_segments(hyp_edit, segs)
                jid = new_id("job")
                execute_write(
                    """
                    INSERT INTO transcription_jobs
                    (id, audio_id, provider, model_name, language_mode, status, transcript_text, reference_text, metadata_json, created_at, is_demo)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0);
                    """,
                    (
                        jid,
                        asr_aid,
                        prov_choice,
                        "manual-or-configured",
                        lang_mode,
                        "Completed",
                        hyp_edit,
                        ref_edit,
                        json.dumps({"aligned_segments": len(aligned)}),
                        utc_now_iso(),
                    ),
                )
                for seg in aligned:
                    execute_write(
                        """
                        INSERT INTO transcription_segments
                        (id, job_id, segment_index, speaker_label, start_sec, end_sec, text, language_tag, confidence)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            new_id("seg"),
                            jid,
                            seg["segment_index"],
                            seg["speaker_label"],
                            seg["start_sec"],
                            seg["end_sec"],
                            seg["text"],
                            lang_mode,
                            0.9,
                        ),
                    )
                st.dataframe(pd.DataFrame(aligned)[["segment_index", "speaker_label", "start_sec", "end_sec", "text"]], width="stretch", hide_index=True, alt="Speaker-labelled aligned transcript segments")
                st.success(f"Saved transcription job `{jid}` with {len(aligned)} aligned segments.")

with tab_eval:
    with st.container(border=True):
        st.subheader("WER & CER Mathematical Evaluation")
        e_col1, e_col2 = st.columns(2)
        eval_model = e_col1.text_input("Model / system name", value="manual-eval-v1", key="wer_model_name")
        eval_dataset = e_col2.text_input("Dataset / batch label", value="Hinglish Custom Set", key="wer_dataset_name")
        eval_lang = st.selectbox("Language mode", ["Hindi-English Code-Switched", "Hindi", "English"], key="wer_lang_mode")

        ref_in = st.text_area(
            "Reference transcript",
            value="मुझे कल से बुखार हो रहा है कृपया डॉक्टर से अपॉइंटमेंट बुक कीजिए",
            height=90,
            key="wer_ref_input",
        )
        hyp_in = st.text_area(
            "Predicted (hypothesis) transcript",
            value="मुझे कल से बुखार हो रहा है कृपया डॉक्टर से अपॉइंटमेंट बुक करें",
            height=90,
            key="wer_hyp_input",
        )
        strip_punct = st.checkbox("Normalize punctuation during WER/CER scoring", value=True, key="wer_strip_punct")

        if st.button("Compute WER / CER & Save Evaluation", type="primary", key="compute_wer_btn"):
            res = evaluate_transcript(ref_in, hyp_in, strip_punctuation=strip_punct)
            if res["empty_reference"]:
                st.warning("Reference transcript is empty — WER/CER edge-case handling applied.")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("WER", f"{res['wer'] * 100:.2f}%")
            m2.metric("CER", f"{res['cer'] * 100:.2f}%")
            m3.metric("Substitutions", str(res["substitutions"]))
            m4.metric("Deletions", str(res["deletions"]))
            m5.metric("Insertions", str(res["insertions"]))

            if res["alignment"]:
                align_df = pd.DataFrame(res["alignment"])
                st.dataframe(align_df, width="stretch", hide_index=True, alt="Word-level Levenshtein alignment")

            eid = new_id("spe")
            execute_write(
                """
                INSERT INTO speech_evaluations
                (id, project_id, job_id, model_name, dataset_name, language_mode, reference_text, hypothesis_text, wer, cer, insertions, deletions, substitutions, ref_words, der, timestamp_mae_sec, methodology, created_at, is_demo)
                VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, 0);
                """,
                (
                    eid,
                    project_id,
                    eval_model,
                    eval_dataset,
                    eval_lang,
                    ref_in,
                    hyp_in,
                    res["wer"],
                    res["cer"],
                    res["insertions"],
                    res["deletions"],
                    res["substitutions"],
                    res["ref_words"],
                    "Exact Levenshtein DP (Unicode NFC normalized)",
                    utc_now_iso(),
                ),
            )
            log_audit_event(
                "Speech Intelligence",
                "WER/CER Evaluation",
                f"Evaluated {eval_model}: WER={res['wer']*100:.1f}%, CER={res['cer']*100:.1f}%",
                project_id=project_id,
            )
            st.success(f"Saved evaluation `{eid}` to database.")

    with st.container(border=True):
        st.markdown("**Evaluation History**")
        hist = fetch_all(
            "SELECT model_name, dataset_name, language_mode, wer, cer, substitutions, deletions, insertions, created_at, is_demo FROM speech_evaluations WHERE project_id = ? ORDER BY created_at DESC;",
            (project_id,),
        )
        if hist:
            st.dataframe(pd.DataFrame(hist), width="stretch", hide_index=True, alt="Speech evaluation history")
        else:
            st.info("No speech evaluations recorded yet.")
