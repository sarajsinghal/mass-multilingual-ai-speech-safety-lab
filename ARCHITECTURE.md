# MASS Lab Architecture

## Layered Modular Design

```text
MASS-Lab/
├── app.py                          # Navigation, sidebar branding, project selector
├── .streamlit/config.toml          # PicnicHealth-inspired light theme tokens
├── app_pages/                      # 9 Streamlit pages (Dashboard + 6 Workspaces + Settings + Docs)
│   ├── 0_dashboard.py
│   ├── 1_speech_intelligence.py
│   ├── 2_language_quality.py
│   ├── 3_safety_evaluation.py
│   ├── 4_privacy_guardrails.py
│   ├── 5_governance_risk.py
│   ├── 6_evaluation_centre.py
│   ├── 7_settings.py
│   └── 8_documentation.py
├── mass_lab/
│   ├── config.py                   # Paths, limits, color palette
│   ├── db/database.py              # SQLite schema, migrations, pre-migration backups, audit log
│   ├── engines/
│   │   ├── speech_engine.py        # WAV validation, VAD, diarisation, alignment, WER/CER
│   │   ├── nlp_engine.py           # Unicode NFC, CSI, NER, TF-IDF+LogReg, similarity
│   │   ├── safety_engine.py        # Injection, jailbreak, toxicity, bias, refusal, agent security
│   │   ├── privacy_engine.py       # PII detection, verified redaction, guardrails, FP/FN
│   │   └── governance_engine.py    # Responsible AI pillars, frameworks, 5x5 risk scoring
│   ├── providers/registry.py       # Centralized Ollama, OpenAI-compatible, Whisper, HF checks
│   ├── data/
│   │   ├── demo_seed.py            # Deterministic synthetic WAVs & demo records (is_demo=1)
│   │   └── skills_matrix.py        # Authoritative 28-skill verification matrix
│   ├── reporting/exporter.py       # PII-redacted CSV & ReportLab PDF exports
│   └── ui/components.py            # Reusable PicnicHealth cards, badges & Altair charts
└── tests/                          # Unit, security, database, export, and AppTest UI tests
```

## Hardware & Memory Profile

Designed for modest CPU laptops (AMD Ryzen 3 7320U, 8 GB RAM):
- Zero multi-GB weights loaded at startup.
- Classical ML classifiers (`scikit-learn` TF-IDF + LogisticRegression) train in `<50 ms` and use `<15 MB` RAM.
- SQLite uses WAL mode for responsive local concurrency.
