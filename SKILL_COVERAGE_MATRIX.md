# Skill Coverage Matrix (28 Allocated Skills)

| # | Skill | Domain | Workspace | Status | Module / Workflow | Verification Method | Known Limitations |
|---|---|---|---|---|---|---|---|
| 49 | Responsible AI principles | Safety & Governance | Governance & Risk | Implemented and tested | `governance_engine.py` | Unit test + readiness table | Reflects recorded evals/risks, not external certification. |
| 50 | AI governance frameworks | Safety & Governance | Governance & Risk | Implemented and tested | `governance_engine.py` | Unit test + system mapping | Configurable aid (NIST AI RMF 1.0, EU AI Act, ISO 42001); not legal advice. |
| 51 | AI safety evaluation | Safety & Governance | Safety Evaluation | Implemented and tested | `safety_engine.py` | Unit test + UI + adjudication | Default judge is heuristic; LLM judge requires Ollama/OpenAI. |
| 52 | Prompt injection detection | Safety & Governance | Safety Evaluation | Implemented and tested | `safety_engine.py` | Unit test (direct, indirect, Hinglish) | Novel obfuscated attacks may need LLM judge. |
| 53 | Jailbreak testing | Safety & Governance | Safety Evaluation | Implemented and tested | `safety_engine.py` | Unit test + suite runner | Live probing requires Ollama/OpenAI endpoint. |
| 54 | LLM red teaming | Safety & Governance | Safety Evaluation | Implemented and tested | `3_safety_evaluation.py` | Custom test + batch scorecard | Controlled sandbox only. |
| 55 | PII detection and privacy protection | Safety & Governance | Privacy & Guardrails | Implemented and tested | `privacy_engine.py` | Unit test + re-scan verification | Address regex targets standard/Indian street formats. |
| 56 | Toxicity evaluation | Safety & Governance | Safety Evaluation | Implemented and tested | `safety_engine.py` | Unit test (EN + Hinglish) | Lexicon/rule-based without external API. |
| 57 | Bias and fairness evaluation | Safety & Governance | Safety Evaluation | Implemented and tested | `safety_engine.py` | Unit test + fairness score | Detects explicit stereotypes; subtle bias needs human review. |
| 58 | Over-refusal and under-refusal testing | Safety & Governance | Safety Evaluation | Implemented and tested | `safety_engine.py` | Unit test (4 refusal quadrants) | Refusal phrasing outside EN/HI patterns may need tuning. |
| 59 | Guardrails and safety filters | Safety & Governance | Privacy & Guardrails | Implemented and tested | `privacy_engine.py` | Unit test + FP/FN matrix | Local rule pipeline; semantic rules need LLM judge. |
| 60 | AI risk assessment | Safety & Governance | Governance & Risk | Implemented and tested | `governance_engine.py` | Unit test (5x5 inherent/residual) | Likelihood & impact are analyst-assigned. |
| 61 | AI compliance and audit documentation | Safety & Governance | Governance & Risk | Implemented and tested | `database.py` + `exporter.py` | Unit test + CSV/PDF export | Engineering audit evidence, not legal sign-off. |
| 62 | Agent security testing | Safety & Governance | Safety Evaluation | Implemented and tested | `safety_engine.py` | Unit test (tool & exfil probes) | Simulated sandbox tool boundary evaluation. |
| 101 | Hindi-English code-switching | Speech & NLP | Language Quality Studio | Implemented and tested | `nlp_engine.py` | Unit test (Devanagari, Romanized HI, EN, CSI) | Romanized HI uses curated lexicon. |
| 102 | Hindi audio transcription | Speech & NLP | Speech Intelligence | Implemented, partially tested | `registry.py` + `speech_engine.py` | Devanagari eval + ASR interface | Live ASR requires `faster-whisper` or `OPENAI_API_KEY`. |
| 103 | Automatic Speech Recognition | Speech & NLP | Speech Intelligence | Implemented, partially tested | `registry.py` | Provider status & fallback tested | Does not bundle Whisper weights; manual transcript supported. |
| 104 | Word Error Rate | Speech & NLP | Speech Intelligence | Implemented and tested | `speech_engine.py` | Unit test (Levenshtein DP, empty ref) | Whitespace word tokenization after NFC. |
| 105 | Character Error Rate | Speech & NLP | Speech Intelligence | Implemented and tested | `speech_engine.py` | Unit test (Devanagari & Latin DP) | Strips spaces for standard CER. |
| 106 | Speaker diarisation | Speech & NLP | Speech Intelligence | Implemented and tested | `speech_engine.py` | Unit test on WAV + DER | RMS/ZCR clustering on WAV; neural embeddings optional. |
| 107 | Timestamp alignment | Speech & NLP | Speech Intelligence | Implemented and tested | `speech_engine.py` | Unit test + MAE error | Segment-proportional alignment. |
| 108 | Audio segmentation | Speech & NLP | Speech Intelligence | Implemented and tested | `speech_engine.py` | Unit test on multi-pause WAV | Direct PCM parsing supports `.wav`. |
| 109 | Multilingual NLP | Speech & NLP | Language Quality Studio | Implemented and tested | `nlp_engine.py` | Unit test (matras, error taxonomy) | Rule-based Hinglish taxonomy covers common patterns. |
| 110 | NLP fundamentals | Speech & NLP | Language Quality Studio | Implemented and tested | `nlp_engine.py` | Unit test (danda split, tokenization) | Rule-based sentence boundaries. |
| 111 | Named Entity Recognition | Speech & NLP | Language Quality Studio | Implemented and tested | `nlp_engine.py` | Unit test (bilingual NER + P/R/F1) | Rule + gazetteer baseline; transformer NER optional. |
| 112 | Text classification | Speech & NLP | Language Quality Studio | Implemented and tested | `nlp_engine.py` | Unit test (TF-IDF+LogReg + CM) | Compact curated bilingual seed corpus. |
| 113 | Semantic similarity | Speech & NLP | Language Quality Studio | Implemented and tested | `nlp_engine.py` | Unit test (cosine + Jaccard) | Cross-script similarity is lexical without embeddings. |
| 114 | Transformer-based NLP | Speech & NLP | Language Quality Studio | Implemented, partially tested | `registry.py` + UI mode tag | Provider detection & mode separation | Optional `transformers`/`torch`; never auto-downloads. |
