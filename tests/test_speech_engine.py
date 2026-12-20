"""Tests for Speech Intelligence engine: validation, VAD, diarisation, alignment, WER/CER."""

from __future__ import annotations

from pathlib import Path

from mass_lab.data.demo_seed import _create_synthetic_wav
from mass_lab.engines.speech_engine import (
    align_transcript_to_segments,
    compute_diarisation_error_rate,
    compute_timestamp_alignment_error,
    diarise_segments,
    evaluate_transcript,
    sanitize_filename,
    segment_wav_audio,
    validate_and_inspect_audio,
)


def test_audio_validation_and_sanitization(tmp_path: Path) -> None:
    assert sanitize_filename("../../etc/passwd.wav") == "passwd.wav"

    bad_ext = validate_and_inspect_audio("clip.exe", b"1234")
    assert not bad_ext.valid

    empty = validate_and_inspect_audio("empty.wav", b"")
    assert not empty.valid

    malformed = validate_and_inspect_audio("bad.wav", b"NOT_A_WAV_HEADER_123456")
    assert not malformed.valid

    wav_file = tmp_path / "sample.wav"
    _create_synthetic_wav(wav_file, [(0.8, 200.0, 0.4), (0.4, 0.0, 0.0), (0.9, 250.0, 0.4)])
    valid = validate_and_inspect_audio("sample.wav", wav_file.read_bytes())
    assert valid.valid
    assert valid.sample_rate_hz == 16000
    assert valid.channels == 1
    assert valid.duration_sec and valid.duration_sec > 1.8
    assert len(valid.waveform_preview) > 0


def test_vad_diarisation_and_alignment(tmp_path: Path) -> None:
    wav_file = tmp_path / "turns.wav"
    _create_synthetic_wav(wav_file, [(1.0, 170.0, 0.4), (0.5, 0.0, 0.0), (1.0, 260.0, 0.4)])
    segs = segment_wav_audio(wav_file, min_silence_sec=0.35, min_segment_sec=0.3)
    assert len(segs) >= 2

    diarised = diarise_segments(segs, max_speakers=2)
    assert all("speaker_label" in s for s in diarised)

    aligned = align_transcript_to_segments("Hello doctor मुझे बुखार है", diarised)
    combined_words = " ".join(s["text"] for s in aligned).split()
    assert combined_words == ["Hello", "doctor", "मुझे", "बुखार", "है"]

    der = compute_diarisation_error_rate(diarised, diarised)
    assert der["der"] == 0.0
    mae = compute_timestamp_alignment_error(diarised, diarised)
    assert mae["overall_mae_sec"] == 0.0


def test_wer_cer_and_edge_cases() -> None:
    perfect = evaluate_transcript("मुझे बुखार है", "मुझे बुखार है")
    assert perfect["wer"] == 0.0
    assert perfect["cer"] == 0.0

    edits = evaluate_transcript("mera order pending hai", "mera order delivered hai now")
    assert edits["substitutions"] == 1
    assert edits["insertions"] == 1
    assert edits["wer"] == 0.5

    empty_both = evaluate_transcript("", "")
    assert empty_both["wer"] == 0.0 and empty_both["empty_reference"]

    empty_ref = evaluate_transcript("", "unexpected words")
    assert empty_ref["wer"] == 1.0 and empty_ref["empty_reference"]
