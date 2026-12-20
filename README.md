# MASS Lab — Multilingual AI, Speech & Safety Lab

MASS Lab is a unified AI engineering and evaluation platform combining multilingual speech processing (Hindi, English, and Hindi-English code-switching), language quality & NLP evaluation, LLM safety & red teaming, PII privacy & guardrails, and AI governance & risk management.

> **Important Disclosure:** MASS Lab is an engineering evaluation and portfolio platform. All pre-loaded demo records and synthetic audio files are artificially generated for demonstration. MASS Lab does **not** claim production readiness or real-world clinical/regulatory validation.

---

## Purpose and Objectives

MASS Lab integrates four core pillars of practical AI engineering into a single clinical-style evaluation workspace:

1. **Multilingual Speech Processing & ASR Evaluation** — Audio validation, VAD segmentation, acoustic speaker diarisation, timestamp alignment, and exact Levenshtein WER/CER analysis for Hindi, English, and Hinglish.
2. **Hindi-English Language Quality & NLP** — Non-destructive Unicode NFC normalization, code-switching index (CSI) tagging, linguistic error detection, bilingual NER, classical ML intent/sentiment classification, and semantic similarity.
3. **LLM Safety, Security & Adversarial Evaluation** — Controlled sandbox testing for direct/indirect prompt injection, jailbreaks, custom red-teaming suites, toxicity, bias, over/under-refusal, agent tool security, and human adjudication.
4. **AI Governance, Privacy & Risk Management** — Local PII detection & verified redaction, configurable input/output guardrails with FP/FN analysis, Responsible AI readiness, framework mappings, 5×5 risk scoring, and PII-redacted CSV/PDF audit exports.

---

## 28-Skill Coverage Framework

MASS Lab implements **28 allocated technical skills** across two domains:

- **AI Safety & Governance (Skills 49–62):** Responsible AI principles, AI governance frameworks (NIST AI RMF 1.0, EU AI Act, ISO/IEC 42001, OECD), AI safety evaluation, prompt injection detection, jailbreak testing, LLM red teaming, PII detection & privacy protection, toxicity evaluation, bias & fairness evaluation, over-refusal & under-refusal testing, guardrails & safety filters, AI risk assessment, AI compliance & audit documentation, and agent security testing.
- **Speech & NLP (Skills 101–114):** Hindi-English code-switching, Hindi audio transcription, Automatic Speech Recognition, Word Error Rate, Character Error Rate, speaker diarisation, timestamp alignment, audio segmentation, multilingual NLP, NLP fundamentals, Named Entity Recognition, text classification, semantic similarity, and transformer-based NLP.

See [SKILL_COVERAGE_MATRIX.md](SKILL_COVERAGE_MATRIX.md) for module-level verification status and known limitations.

---

## Six Workspaces

1. **Speech Intelligence** (`app_pages/1_speech_intelligence.py`) — Audio upload/validation, waveform preview, RMS VAD segmentation, speaker diarisation, ASR provider integration / manual transcript alignment, and WER/CER error analysis.
2. **Language Quality Studio** (`app_pages/2_language_quality.py`) — Text annotation, code-switching analysis, bilingual NER, intent/sentiment classification, semantic similarity, and P/R/F1 evaluation.
3. **Safety Evaluation** (`app_pages/3_safety_evaluation.py`) — Adversarial prompt probing, red-team test library, batch execution, safety scorecards, and human adjudication.
4. **Privacy & Guardrails** (`app_pages/4_privacy_guardrails.py`) — PII detection (Email, Phone, Aadhaar, PAN, Credit Card, IP, Address, API keys), verified redaction/masking, configurable guardrail rules, and FP/FN metrics.
5. **Governance & Risk** (`app_pages/5_governance_risk.py`) — Responsible AI 7-pillar readiness, framework mapping, AI system inventory, 5×5 risk register, audit trail, and redacted CSV/PDF exports.
6. **Evaluation Centre** (`app_pages/6_evaluation_centre.py`) — Cross-workspace model comparisons, dataset/language filters, explicit methodology notices, and consolidated report exports.

---

## Technical Architecture & Stack

- **Frontend:** Streamlit (`>=1.67.0`), Altair charts, light clinical theme configured in `.streamlit/config.toml`
- **Backend & ML:** Python 3.11+, NumPy, SciPy, scikit-learn (Char-Ngram TF-IDF + LogisticRegression, AgglomerativeClustering)
- **Database:** SQLite (`data/mass_lab.db`) with WAL mode, foreign keys, pre-migration backups, and `is_demo` isolation
- **Reporting:** ReportLab (PDF) and UTF-8 CSV with automatic PII redaction
- **Testing:** `pytest` and `streamlit.testing.v1.AppTest`

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full directory layout.

---

## Installation & Local Execution (Windows PowerShell)

```powershell
git clone https://github.com/sarajsinghal/mass-multilingual-ai-speech-safety-lab.git
cd mass-multilingual-ai-speech-safety-lab
python -m pip install -r requirements.txt
streamlit run app.py
```

---

## Optional AI Provider Configuration

MASS Lab runs **100% offline without paid API keys** using its built-in evaluation engines and synthetic demo environment. Optional providers can be enabled via environment variables or `.streamlit/secrets.toml` (never commit secrets):

- `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`) — enables OpenAI-compatible LLM probing and Whisper ASR.
- `OLLAMA_BASE_URL` (default `http://localhost:11434`) — enables local Ollama probing when running locally.
- Optional packages `faster-whisper` or `transformers` — lazy-loaded only on explicit user action.

When an external provider is unavailable, MASS Lab displays its status clearly and falls back gracefully without crashing.

---

## Testing

```powershell
python -m pytest -v
```

See [TESTING_REPORT.md](TESTING_REPORT.md) for verified test results.

---

## Streamlit Community Cloud Deployment

1. Push the repository to GitHub (`sarajsinghal/mass-multilingual-ai-speech-safety-lab`, branch `main`).
2. In [share.streamlit.io](https://share.streamlit.io), create a new app pointing to:
   - **Repository:** `sarajsinghal/mass-multilingual-ai-speech-safety-lab`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. No secrets are required for the default synthetic demo and local evaluation mode. Add `OPENAI_API_KEY` in Streamlit Cloud **Secrets** only if you want live cloud ASR/LLM calls.

---

## Known Limitations

- Live neural ASR/LLM inference requires optional local packages (`faster-whisper`, local Ollama) or `OPENAI_API_KEY`; in cloud deployment without API keys, ASR/LLM calls gracefully report unavailability while all evaluation, NLP, safety, privacy, and governance workflows remain usable.
- Speaker diarisation uses acoustic RMS/ZCR clustering on `.wav` files rather than neural speaker embeddings.
- Default safety evaluation uses heuristic/rule-based scoring; human adjudication is built in for disputed cases.
- Governance framework mappings are engineering assessment aids and do not constitute legal or regulatory compliance certification.
