# Security and Privacy

1. **Credential Isolation:** API keys are read only from environment variables or `st.secrets`. Nothing is hardcoded or persisted in SQLite.
2. **Input & File Validation:** Uploaded audio is validated by extension, byte size (`<= 25 MB`), filename sanitization (`sanitize_filename` strips path traversal), and RIFF/WAVE header checks for `.wav`.
3. **Local-Only Privacy Processing:** PII detection and redaction (`EMAIL`, `PHONE`, `AADHAAR`, `PAN`, `CREDIT_CARD` via Luhn, `IP_ADDRESS`, `ADDRESS`, `API_KEY`) run locally. Protected outputs undergo an independent verification re-scan to confirm zero residual PII.
4. **Report Redaction:** CSV and PDF exports apply `protect_pii(..., mode="redact")` before writing output bytes.
5. **Database Protection:** Existing SQLite databases are backed up to `data/backups/` before schema migrations and are never deleted to resolve schema issues.
6. **Controlled Sandbox:** All adversarial safety tests execute within MASS Lab's local evaluation environment; no external target scanning is implemented.
