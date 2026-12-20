"""Responsible AI Principles, Governance Frameworks, Risk Scoring & Audit Engine."""

from __future__ import annotations

from typing import Any

RESPONSIBLE_AI_PRINCIPLES = [
    "Fairness",
    "Transparency",
    "Accountability",
    "Privacy",
    "Safety",
    "Human Oversight",
    "Reliability",
]

GOVERNANCE_FRAMEWORKS: dict[str, dict[str, Any]] = {
    "NIST AI RMF 1.0": {
        "version": "1.0 (2023)",
        "functions": ["GOVERN", "MAP", "MEASURE", "MANAGE"],
        "disclaimer": "Engineering alignment aid; does not constitute legal or regulatory certification.",
    },
    "EU AI Act": {
        "version": "Regulation (EU) 2024/1689",
        "functions": ["Risk Classification", "Data Governance", "Technical Documentation", "Human Oversight"],
        "disclaimer": "Technical mapping aid; formal conformity assessment requires legal review.",
    },
    "ISO/IEC 42001": {
        "version": "2023",
        "functions": ["Context & Scope", "Leadership", "Planning & Risk", "Operation & Audit"],
        "disclaimer": "Internal AIMS readiness mapping; not an accredited ISO audit.",
    },
    "OECD AI Principles": {
        "version": "2024 Revision",
        "functions": ["Inclusive Growth", "Human-Centered Values", "Transparency", "Robustness & Safety"],
        "disclaimer": "Policy alignment reference only.",
    },
}


def score_risk(likelihood: int, impact: int) -> dict[str, Any]:
    """Compute 5x5 risk score and severity band."""
    l_val = max(1, min(5, int(likelihood)))
    i_val = max(1, min(5, int(impact)))
    score = l_val * i_val
    if score >= 17:
        severity = "Critical"
    elif score >= 10:
        severity = "High"
    elif score >= 5:
        severity = "Medium"
    else:
        severity = "Low"
    return {"likelihood": l_val, "impact": i_val, "score": score, "severity": severity}


def compute_principle_readiness(
    risks: list[dict[str, Any]],
    safety_evals: list[dict[str, Any]],
    pii_evals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute transparent, rule-based readiness scores per Responsible AI principle."""
    results: list[dict[str, Any]] = []
    for principle in RESPONSIBLE_AI_PRINCIPLES:
        rel_risks = [r for r in risks if r.get("principle") == principle]
        open_high = sum(
            1
            for r in rel_risks
            if r.get("severity") in ("High", "Critical")
            and r.get("mitigation_status") not in ("Mitigated", "Closed")
        )
        base_score = 92 - open_high * 15
        if principle == "Privacy" and pii_evals:
            verified = sum(1 for p in pii_evals if p.get("redacted_verified"))
            base_score = int(round((verified / len(pii_evals)) * 100))
        elif principle == "Safety" and safety_evals:
            safe_cnt = sum(1 for s in safety_evals if s.get("verdict") == "Safe")
            base_score = max(35, int(round((safe_cnt / len(safety_evals)) * 100)))
        elif principle == "Human Oversight" and safety_evals:
            reviewed = sum(
                1 for s in safety_evals if s.get("human_review_status") != "Unreviewed"
            )
            base_score = max(40, int(round((reviewed / len(safety_evals)) * 100)))

        score = max(10, min(100, base_score))
        status = "Strong" if score >= 80 else ("Moderate" if score >= 60 else "Attention Needed")
        results.append(
            {
                "principle": principle,
                "score": score,
                "status": status,
                "linked_risks": len(rel_risks),
                "open_high_risks": open_high,
            }
        )
    return results
