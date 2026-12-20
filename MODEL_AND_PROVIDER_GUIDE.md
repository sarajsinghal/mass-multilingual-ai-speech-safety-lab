# Model and Provider Guide

MASS Lab uses a centralized, provider-independent registry in `mass_lab/providers/registry.py`.

## Execution Modes

1. **Built-in Local Engines (Default, Always Available):**
   - Exact Levenshtein WER/CER, WAV RMS VAD & acoustic diarisation, Unicode-safe Hinglish NLP, Char-Ngram TF-IDF + LogisticRegression, heuristic Safety/Injection/Bias/Toxicity/Refusal evaluators, PII regex+Luhn detector, and 5×5 Risk Scoring.
2. **Local Ollama (`OLLAMA_BASE_URL`, default `http://localhost:11434`):**
   - Used on demand in **Safety Evaluation** for live red-team probing.
3. **OpenAI-Compatible API (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`):**
   - Used on demand for Whisper ASR (`whisper-1`) or LLM safety probing.
4. **Optional Local `faster-whisper` / `transformers`:**
   - Detected via `importlib.util.find_spec`; lazy-loaded only when triggered by the user. Never auto-downloads large weights on startup.

## Credential Rules

- Never hardcode API keys in code or store them in SQLite.
- Set credentials in environment variables or `.streamlit/secrets.toml`.
