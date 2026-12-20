"""Speech processing, acoustic segmentation, diarisation, and WER/CER evaluation."""

from __future__ import annotations

import math
import re
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mass_lab.config import MAX_AUDIO_UPLOAD_MB, SUPPORTED_AUDIO_EXTENSIONS


@dataclass
class AudioValidationResult:
    valid: bool
    error: str | None = None
    safe_filename: str = ""
    file_format: str = ""
    file_size_bytes: int = 0
    duration_sec: float | None = None
    sample_rate_hz: int | None = None
    channels: int | None = None
    sample_width_bytes: int | None = None
    waveform_preview: list[float] = field(default_factory=list)
    notes: str = ""


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal and unsafe characters."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return cleaned or "uploaded_file"


def validate_and_inspect_audio(
    filename: str, raw_bytes: bytes
) -> AudioValidationResult:
    """Validate audio file extension, size, and extract WAV metadata/waveform if PCM WAV."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    size_bytes = len(raw_bytes)

    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        return AudioValidationResult(
            valid=False,
            error=f"Unsupported audio format '{ext}'. Supported: {', '.join(SUPPORTED_AUDIO_EXTENSIONS)}",
            safe_filename=safe_name,
            file_format=ext,
            file_size_bytes=size_bytes,
        )
    if size_bytes == 0:
        return AudioValidationResult(
            valid=False,
            error="Uploaded audio file is empty (0 bytes).",
            safe_filename=safe_name,
            file_format=ext,
            file_size_bytes=0,
        )
    if size_bytes > MAX_AUDIO_UPLOAD_MB * 1024 * 1024:
        return AudioValidationResult(
            valid=False,
            error=f"File exceeds {MAX_AUDIO_UPLOAD_MB} MB limit ({size_bytes / (1024*1024):.2f} MB).",
            safe_filename=safe_name,
            file_format=ext,
            file_size_bytes=size_bytes,
        )

    if ext == ".wav":
        if not (raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE"):
            return AudioValidationResult(
                valid=False,
                error="Malformed WAV header (missing RIFF/WAVE signature).",
                safe_filename=safe_name,
                file_format=ext,
                file_size_bytes=size_bytes,
            )
        try:
            import io

            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                sample_width = wf.getsampwidth()
                n_frames = wf.getnframes()
                duration = round(n_frames / float(sample_rate), 3) if sample_rate > 0 else 0.0
                frames = wf.readframes(min(n_frames, sample_rate * 120))
                waveform = _extract_waveform_envelope(frames, sample_width, channels, points=120)
            return AudioValidationResult(
                valid=True,
                safe_filename=safe_name,
                file_format=ext,
                file_size_bytes=size_bytes,
                duration_sec=duration,
                sample_rate_hz=sample_rate,
                channels=channels,
                sample_width_bytes=sample_width,
                waveform_preview=waveform,
                notes="PCM WAV metadata extracted directly via wave module.",
            )
        except Exception as exc:
            return AudioValidationResult(
                valid=False,
                error=f"Failed to parse WAV audio: {exc}",
                safe_filename=safe_name,
                file_format=ext,
                file_size_bytes=size_bytes,
            )

    return AudioValidationResult(
        valid=True,
        safe_filename=safe_name,
        file_format=ext,
        file_size_bytes=size_bytes,
        notes=(
            f"Validated {ext} container by extension and size. "
            "Detailed frame/sample-rate inspection requires PCM WAV or optional ffmpeg/soundfile."
        ),
    )


def _pcm_to_mono_float(frames: bytes, sample_width: int, channels: int) -> np.ndarray:
    """Convert raw PCM bytes to normalized mono float32 array in [-1, 1]."""
    if not frames:
        return np.array([], dtype=np.float32)
    if sample_width == 1:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return np.array([], dtype=np.float32)
    if channels > 1 and len(arr) >= channels:
        usable = (len(arr) // channels) * channels
        arr = arr[:usable].reshape(-1, channels).mean(axis=1)
    return arr


def _extract_waveform_envelope(
    frames: bytes, sample_width: int, channels: int, points: int = 120
) -> list[float]:
    mono = _pcm_to_mono_float(frames, sample_width, channels)
    if len(mono) == 0:
        return []
    bins = np.array_split(np.abs(mono), min(points, len(mono)))
    return [round(float(b.max()), 4) for b in bins if len(b) > 0]


def segment_wav_audio(
    wav_path: Path,
    frame_ms: int = 30,
    silence_threshold_rms: float = 0.015,
    min_silence_sec: float = 0.35,
    min_segment_sec: float = 0.4,
) -> list[dict[str, Any]]:
    """Segment a PCM WAV file into speech regions using short-time RMS energy VAD."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())

    mono = _pcm_to_mono_float(frames, sw, ch)
    if len(mono) == 0 or sr <= 0:
        return []

    frame_len = max(1, int(sr * frame_ms / 1000.0))
    n_frames = len(mono) // frame_len
    if n_frames == 0:
        return [
            {
                "segment_index": 0,
                "start_sec": 0.0,
                "end_sec": round(len(mono) / sr, 3),
                "duration_sec": round(len(mono) / sr, 3),
                "rms_energy": round(float(np.sqrt(np.mean(mono**2))), 5),
            }
        ]

    trimmed = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(trimmed**2, axis=1))
    # Adaptive floor: use max of user threshold and 15% of 90th percentile energy
    adaptive_thresh = max(silence_threshold_rms, float(np.percentile(rms, 90)) * 0.12)
    is_speech = rms >= adaptive_thresh

    min_silence_frames = max(1, int(min_silence_sec * 1000.0 / frame_ms))
    raw_regions: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    silence_run = 0

    for idx, active in enumerate(is_speech):
        if active:
            if not in_seg:
                in_seg = True
                seg_start = idx
            silence_run = 0
        else:
            if in_seg:
                silence_run += 1
                if silence_run >= min_silence_frames:
                    raw_regions.append((seg_start, idx - silence_run + 1))
                    in_seg = False
                    silence_run = 0
    if in_seg:
        raw_regions.append((seg_start, n_frames))

    segments: list[dict[str, Any]] = []
    for s_idx, e_idx in raw_regions:
        start_sec = round(s_idx * frame_len / sr, 3)
        end_sec = round(e_idx * frame_len / sr, 3)
        dur = round(end_sec - start_sec, 3)
        if dur < min_segment_sec:
            continue
        seg_audio = mono[s_idx * frame_len : e_idx * frame_len]
        seg_rms = float(np.sqrt(np.mean(seg_audio**2))) if len(seg_audio) > 0 else 0.0
        zcr = float(np.mean(np.abs(np.diff(np.signbit(seg_audio))))) if len(seg_audio) > 1 else 0.0
        segments.append(
            {
                "segment_index": len(segments),
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": dur,
                "rms_energy": round(seg_rms, 5),
                "zcr": round(zcr, 5),
            }
        )

    if not segments:
        total_dur = round(len(mono) / sr, 3)
        segments.append(
            {
                "segment_index": 0,
                "start_sec": 0.0,
                "end_sec": total_dur,
                "duration_sec": total_dur,
                "rms_energy": round(float(np.sqrt(np.mean(mono**2))), 5),
                "zcr": 0.0,
            }
        )
    return segments


def diarise_segments(
    segments: list[dict[str, Any]], max_speakers: int = 2
) -> list[dict[str, Any]]:
    """Assign speaker labels to acoustic segments using acoustic feature clustering."""
    if not segments:
        return []
    if len(segments) == 1 or max_speakers <= 1:
        return [{**seg, "speaker_label": "Speaker A"} for seg in segments]

    features = np.array(
        [[seg.get("rms_energy", 0.0), seg.get("zcr", 0.0)] for seg in segments],
        dtype=np.float64,
    )
    std = features.std(axis=0)
    std[std == 0] = 1.0
    norm_feat = (features - features.mean(axis=0)) / std

    try:
        from sklearn.cluster import AgglomerativeClustering

        n_clusters = min(max_speakers, len(segments))
        labels = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(norm_feat)
    except Exception:
        # Fallback: median split on ZCR
        med = float(np.median(norm_feat[:, 1]))
        labels = [0 if row[1] <= med else 1 for row in norm_feat]

    # Normalize label order so first appearing speaker is Speaker A
    mapping: dict[int, str] = {}
    letters = "ABCDEFGH"
    result: list[dict[str, Any]] = []
    for seg, raw_lbl in zip(segments, labels):
        lbl_int = int(raw_lbl)
        if lbl_int not in mapping:
            mapping[lbl_int] = f"Speaker {letters[len(mapping) % len(letters)]}"
        result.append({**seg, "speaker_label": mapping[lbl_int]})
    return result


def align_transcript_to_segments(
    transcript_text: str, segments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Proportionally align transcript words to acoustic segments by segment duration."""
    words = transcript_text.strip().split()
    if not segments:
        return []
    if not words:
        return [{**seg, "text": ""} for seg in segments]

    total_dur = sum(max(0.1, float(s.get("duration_sec", 1.0))) for s in segments)
    aligned: list[dict[str, Any]] = []
    cursor = 0
    for idx, seg in enumerate(segments):
        if idx == len(segments) - 1:
            chunk = words[cursor:]
        else:
            share = max(0.1, float(seg.get("duration_sec", 1.0))) / total_dur
            count = max(1, int(round(share * len(words)))) if cursor < len(words) else 0
            chunk = words[cursor : cursor + count]
            cursor += len(chunk)
        aligned.append({**seg, "text": " ".join(chunk)})
    return aligned


def compute_timestamp_alignment_error(
    reference_segments: list[dict[str, Any]],
    predicted_segments: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute Mean Absolute Error (seconds) for start/end timestamps across paired segments."""
    n = min(len(reference_segments), len(predicted_segments))
    if n == 0:
        return {"paired_segments": 0, "start_mae_sec": 0.0, "end_mae_sec": 0.0, "overall_mae_sec": 0.0}
    start_errs = [
        abs(float(reference_segments[i]["start_sec"]) - float(predicted_segments[i]["start_sec"]))
        for i in range(n)
    ]
    end_errs = [
        abs(float(reference_segments[i]["end_sec"]) - float(predicted_segments[i]["end_sec"]))
        for i in range(n)
    ]
    s_mae = sum(start_errs) / n
    e_mae = sum(end_errs) / n
    return {
        "paired_segments": n,
        "start_mae_sec": round(s_mae, 4),
        "end_mae_sec": round(e_mae, 4),
        "overall_mae_sec": round((s_mae + e_mae) / 2.0, 4),
    }


def compute_diarisation_error_rate(
    reference_segments: list[dict[str, Any]],
    predicted_segments: list[dict[str, Any]],
    step_sec: float = 0.05,
) -> dict[str, float]:
    """Compute frame-level Diarisation Error Rate (DER) with optimal speaker label mapping."""
    if not reference_segments:
        return {"der": 0.0, "total_ref_speech_sec": 0.0, "matched_sec": 0.0}
    max_t = max(
        [float(s["end_sec"]) for s in reference_segments]
        + [float(s["end_sec"]) for s in predicted_segments]
        + [0.1]
    )
    times = np.arange(0.0, max_t, step_sec)

    def _assign(segs: list[dict[str, Any]]) -> list[str | None]:
        out: list[str | None] = []
        for t in times:
            lbl = None
            for s in segs:
                if float(s["start_sec"]) <= t < float(s["end_sec"]):
                    lbl = str(s.get("speaker_label", "Speaker A"))
                    break
            out.append(lbl)
        return out

    ref_frames = _assign(reference_segments)
    pred_frames = _assign(predicted_segments)

    # Greedy co-occurrence mapping from predicted speaker -> reference speaker
    pairs: dict[tuple[str, str], int] = {}
    for r, p in zip(ref_frames, pred_frames):
        if r is not None and p is not None:
            pairs[(p, r)] = pairs.get((p, r), 0) + 1
    p_to_r: dict[str, str] = {}
    used_r: set[str] = set()
    for (p, r), _ in sorted(pairs.items(), key=lambda x: -x[1]):
        if p not in p_to_r and r not in used_r:
            p_to_r[p] = r
            used_r.add(r)

    total_ref = sum(1 for r in ref_frames if r is not None)
    if total_ref == 0:
        return {"der": 0.0, "total_ref_speech_sec": 0.0, "matched_sec": 0.0}

    errors = 0
    matched = 0
    for r, p in zip(ref_frames, pred_frames):
        mapped_p = p_to_r.get(p, p) if p is not None else None
        if r is None and mapped_p is not None:
            errors += 1  # false alarm
        elif r is not None and mapped_p is None:
            errors += 1  # missed speech
        elif r is not None and mapped_p != r:
            errors += 1  # speaker confusion
        elif r is not None and mapped_p == r:
            matched += 1

    der = round(errors / float(total_ref), 4)
    return {
        "der": der,
        "total_ref_speech_sec": round(total_ref * step_sec, 3),
        "matched_sec": round(matched * step_sec, 3),
    }


def normalize_for_asr_eval(text: str, strip_punctuation: bool = True) -> str:
    """Unicode-NFC normalize text while preserving Hindi Devanagari matras and Latin words."""
    norm = unicodedata.normalize("NFC", text or "").strip().lower()
    if strip_punctuation:
        # Preserve Devanagari (\u0900-\u097F), Latin alphanumeric, and whitespace
        norm = re.sub(r"[^\w\s\u0900-\u097F]", " ", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def _levenshtein_backtrace(
    ref_tokens: list[str], hyp_tokens: list[str]
) -> tuple[int, int, int, int, list[dict[str, str]]]:
    """Compute exact Levenshtein distance, S/D/I counts, and token alignment."""
    n = len(ref_tokens)
    m = len(hyp_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    op = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        op[i][0] = "delete"
    for j in range(1, m + 1):
        dp[0][j] = j
        op[0][j] = "insert"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                op[i][j] = "equal"
            else:
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1
                best = min(sub_cost, del_cost, ins_cost)
                dp[i][j] = best
                if best == sub_cost:
                    op[i][j] = "replace"
                elif best == del_cost:
                    op[i][j] = "delete"
                else:
                    op[i][j] = "insert"

    i, j = n, m
    subs = dels = ins = 0
    alignment: list[dict[str, str]] = []
    while i > 0 or j > 0:
        cur_op = op[i][j]
        if cur_op == "equal":
            alignment.append({"op": "equal", "ref": ref_tokens[i - 1], "hyp": hyp_tokens[j - 1]})
            i -= 1
            j -= 1
        elif cur_op == "replace":
            subs += 1
            alignment.append({"op": "replace", "ref": ref_tokens[i - 1], "hyp": hyp_tokens[j - 1]})
            i -= 1
            j -= 1
        elif cur_op == "delete":
            dels += 1
            alignment.append({"op": "delete", "ref": ref_tokens[i - 1], "hyp": ""})
            i -= 1
        else:
            ins += 1
            alignment.append({"op": "insert", "ref": "", "hyp": hyp_tokens[j - 1]})
            j -= 1

    alignment.reverse()
    return dp[n][m], subs, dels, ins, alignment


def evaluate_transcript(
    reference: str, hypothesis: str, strip_punctuation: bool = True
) -> dict[str, Any]:
    """Compute exact WER, CER, S/D/I counts, and word alignment with empty-reference handling."""
    ref_norm = normalize_for_asr_eval(reference, strip_punctuation=strip_punctuation)
    hyp_norm = normalize_for_asr_eval(hypothesis, strip_punctuation=strip_punctuation)

    ref_words = ref_norm.split() if ref_norm else []
    hyp_words = hyp_norm.split() if hyp_norm else []

    empty_ref = len(ref_words) == 0
    if empty_ref and len(hyp_words) == 0:
        return {
            "wer": 0.0,
            "cer": 0.0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
            "ref_words": 0,
            "hyp_words": 0,
            "ref_chars": 0,
            "hyp_chars": 0,
            "empty_reference": True,
            "alignment": [],
            "ref_normalized": ref_norm,
            "hyp_normalized": hyp_norm,
        }

    w_dist, subs, dels, ins, alignment = _levenshtein_backtrace(ref_words, hyp_words)
    wer = 1.0 if empty_ref else round(w_dist / float(len(ref_words)), 4)

    ref_chars = list(ref_norm.replace(" ", ""))
    hyp_chars = list(hyp_norm.replace(" ", ""))
    if len(ref_chars) == 0 and len(hyp_chars) == 0:
        cer = 0.0
    elif len(ref_chars) == 0:
        cer = 1.0
    else:
        c_dist, _, _, _, _ = _levenshtein_backtrace(ref_chars, hyp_chars)
        cer = round(c_dist / float(len(ref_chars)), 4)

    return {
        "wer": wer,
        "cer": cer,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_words": len(ref_words),
        "hyp_words": len(hyp_words),
        "ref_chars": len(ref_chars),
        "hyp_chars": len(hyp_chars),
        "empty_reference": empty_ref,
        "alignment": alignment,
        "ref_normalized": ref_norm,
        "hyp_normalized": hyp_norm,
    }
