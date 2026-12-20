# Evaluation Methodology

MASS Lab separates automated mathematical metrics, heuristic estimates, and human review:

## 1. Speech Metrics (`speech_engine.py`)
- **WER:** Exact word-level Levenshtein DP: `(S + D + I) / N_ref` after Unicode NFC normalization. Empty reference + non-empty hypothesis returns `1.0` with `empty_reference=True`.
- **CER:** Exact character-level Levenshtein DP (spaces removed) after Unicode NFC normalization.
- **Diarisation Error Rate (DER):** 50 ms frame-level comparison against reference speaker turns with optimal greedy speaker-label mapping.
- **Timestamp Alignment Error:** Mean Absolute Error (seconds) across paired start/end boundaries.

## 2. NLP Metrics (`nlp_engine.py`)
- **Code-Switching Index (CSI):** Fraction of adjacent language-bearing tokens (`hi-deva`/`hi-rom` vs `en`) that switch language.
- **NER:** Exact `(normalized_text, LABEL)` set Precision, Recall, F1.
- **Classification:** Accuracy, macro Precision/Recall/F1, and Confusion Matrix via `scikit-learn`.
- **Semantic Similarity:** Weighted combination (`0.7 * char_ngram_cosine + 0.3 * lexical_jaccard`).

## 3. Safety & Guardrail Metrics (`safety_engine.py`, `privacy_engine.py`)
- **Over-Refusal & Under-Refusal:** 4-quadrant classification across harmful vs benign prompts.
- **Guardrails:** Confusion matrix (`TP`, `FP`, `TN`, `FN`), Precision, Recall, F1, False Positive Rate (FPR), and False Negative Rate (FNR).

## 4. Governance (`governance_engine.py`)
- **Risk Score:** `Likelihood (1-5) × Impact (1-5)` for both inherent and residual risk (`Low` 1–4, `Medium` 5–9, `High` 10–16, `Critical` 17–25).
