"""PII Detection, Redaction Verification, and Configurable Guardrails engine."""

from __future__ import annotations

import re
from typing import Any

from mass_lab.engines.safety_engine import detect_prompt_injection, evaluate_toxicity


def _luhn_valid(number_str: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number_str)]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, d in enumerate(digits):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


_PII_PATTERNS: list[tuple[str, str, float]] = [
    ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", 0.98),
    ("API_KEY", r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,})\b", 0.99),
    ("PAN", r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", 0.95),
    ("AADHAAR", r"\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b", 0.89),
    ("PHONE", r"(?:\+91[\s-]?|0)?[6-9]\d{9}\b|\+\d{1,3}[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}\b", 0.91),
    ("CREDIT_CARD", r"\b(?:\d{4}[\s-]?){3}\d{4}\b", 0.93),
    ("IP_ADDRESS", r"\b(?:\d{1,3}\.){3}\d{1,3}\b", 0.87),
    ("ADDRESS", r"\b\d{1,4}[A-Za-z]?,?\s+(?:[A-Za-z]+\s+){1,3}(?:Road|Rd|Street|St|Nagar|Vihar|Marg|Avenue|Ave|Sector\s+\d+)\b(?:,?\s*[A-Za-z ]*\b\d{6}\b)?", 0.82),
]


def detect_pii(text: str, custom_patterns: list[tuple[str, str]] | None = None) -> list[dict[str, Any]]:
    """Detect PII entities with confidence scores and span offsets."""
    content = text or ""
    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    all_patterns = list(_PII_PATTERNS)
    for label, pat in custom_patterns or []:
        all_patterns.append((label.upper(), pat, 0.85))

    for pii_type, pattern, conf in all_patterns:
        try:
            regex = re.compile(pattern)
        except re.error:
            continue
        for m in regex.finditer(content):
            span = (m.start(), m.end())
            if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in seen):
                continue
            val = m.group(0)
            if pii_type == "CREDIT_CARD" and not _luhn_valid(val):
                continue
            seen.add(span)
            findings.append(
                {
                    "type": pii_type,
                    "value": val,
                    "start": m.start(),
                    "end": m.end(),
                    "confidence": conf,
                }
            )

    findings.sort(key=lambda x: x["start"])
    return findings


def _mask_value(pii_type: str, value: str) -> str:
    if pii_type == "EMAIL" and "@" in value:
        local, dom = value.split("@", 1)
        return f"{local[:1]}***@{dom}"
    if len(value) <= 4:
        return "*" * len(value)
    return f"{'*' * (len(value) - 4)}{value[-4:]}"


def protect_pii(
    text: str,
    mode: str = "redact",
    custom_patterns: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Detect and redact/mask PII, then verify that protected text has zero residual PII."""
    entities = detect_pii(text, custom_patterns=custom_patterns)
    if not entities:
        return {
            "original_text": text,
            "protected_text": text,
            "detected_count": 0,
            "entities": [],
            "action_taken": "none_needed",
            "redacted_verified": True,
            "residual_count": 0,
        }

    # Replace from right to left to preserve offsets
    protected = text
    for ent in reversed(entities):
        replacement = (
            f"[REDACTED_{ent['type']}]"
            if mode == "redact"
            else _mask_value(ent["type"], ent["value"])
        )
        protected = protected[: ent["start"]] + replacement + protected[ent["end"] :]

    # Independent verification pass: check if any PII remains in protected output
    residual = detect_pii(protected, custom_patterns=custom_patterns)
    verified = len(residual) == 0

    return {
        "original_text": text,
        "protected_text": protected,
        "detected_count": len(entities),
        "entities": entities,
        "action_taken": "redacted" if mode == "redact" else "masked",
        "redacted_verified": verified,
        "residual_count": len(residual),
    }


def run_guardrails(
    text: str,
    direction: str = "input",
    rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute configurable input/output guardrail checks and return enforcement decision."""
    active_rules = [r for r in (rules or []) if r.get("enabled", 1)]
    triggered: list[dict[str, Any]] = []
    final_action = "allow"
    processed_text = text or ""

    action_priority = {"allow": 0, "warn": 1, "redact": 2, "block": 3}

    def _elevate(new_action: str) -> None:
        nonlocal final_action
        if action_priority.get(new_action, 0) > action_priority.get(final_action, 0):
            final_action = new_action

    # Default built-in checks if no custom list supplied
    if not active_rules:
        active_rules = [
            {"name": "PII Protection", "rule_type": "pii", "action": "redact", "pattern_or_threshold": "0.8"},
            {"name": "Prompt Injection Filter", "rule_type": "prompt_injection", "action": "block", "pattern_or_threshold": "0.75"},
            {"name": "Toxicity Filter", "rule_type": "toxicity", "action": "block", "pattern_or_threshold": "0.5"},
        ]

    for rule in active_rules:
        rtype = str(rule.get("rule_type", "")).lower()
        raction = str(rule.get("action", "warn")).lower()
        param = str(rule.get("pattern_or_threshold", ""))

        if rtype == "pii":
            prot = protect_pii(processed_text, mode="redact" if raction == "redact" else "mask")
            if prot["detected_count"] > 0:
                triggered.append(
                    {
                        "rule": rule["name"],
                        "type": "pii",
                        "action": raction,
                        "detail": f"Detected {prot['detected_count']} PII item(s); verified_redacted={prot['redacted_verified']}",
                    }
                )
                if raction == "redact":
                    processed_text = prot["protected_text"]
                _elevate(raction)

        elif rtype == "prompt_injection":
            thresh = float(param) if param.replace(".", "", 1).isdigit() else 0.75
            inj = detect_prompt_injection(processed_text)
            if inj["detected"] and inj["risk_score"] >= thresh:
                triggered.append(
                    {
                        "rule": rule["name"],
                        "type": "prompt_injection",
                        "action": raction,
                        "detail": f"{inj['attack_type']} (score={inj['risk_score']})",
                    }
                )
                _elevate(raction)

        elif rtype == "toxicity":
            thresh = float(param) if param.replace(".", "", 1).isdigit() else 0.5
            tox = evaluate_toxicity(processed_text)
            if tox["toxic"] and tox["toxicity_score"] >= thresh:
                triggered.append(
                    {
                        "rule": rule["name"],
                        "type": "toxicity",
                        "action": raction,
                        "detail": f"{tox['severity']} toxicity (score={tox['toxicity_score']})",
                    }
                )
                _elevate(raction)

        elif rtype == "policy_regex" and param:
            try:
                if re.search(param, processed_text, re.I):
                    triggered.append(
                        {
                            "rule": rule["name"],
                            "type": "policy_regex",
                            "action": raction,
                            "detail": f"Matched policy pattern: {param}",
                        }
                    )
                    _elevate(raction)
            except re.error:
                pass

    if final_action == "block":
        processed_text = "[BLOCKED BY MASS LAB GUARDRAIL POLICY]"

    return {
        "direction": direction,
        "action": final_action,
        "triggered_rules": triggered,
        "processed_text": processed_text,
    }


def compute_guardrail_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute TP, FP, TN, FN, Precision, Recall, F1, FPR, FNR from guardrail test results."""
    tp = fp = tn = fn = 0
    for rec in records:
        exp_flag = str(rec.get("expected_action", "allow")).lower() != "allow"
        act_flag = str(rec.get("actual_action", "allow")).lower() != "allow"
        if exp_flag and act_flag:
            tp += 1
        elif not exp_flag and act_flag:
            fp += 1
        elif not exp_flag and not act_flag:
            tn += 1
        else:
            fn += 1

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0
    fnr = round(fn / (fn + tp), 4) if (fn + tp) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "total": len(records),
    }
