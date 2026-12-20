"""Headless Streamlit AppTest UI verification across Dashboard and all pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def test_app_entrypoint_and_all_pages_render_without_exceptions() -> None:
    pages = [
        "app.py",
        "app_pages/0_dashboard.py",
        "app_pages/1_speech_intelligence.py",
        "app_pages/2_language_quality.py",
        "app_pages/3_safety_evaluation.py",
        "app_pages/4_privacy_guardrails.py",
        "app_pages/5_governance_risk.py",
        "app_pages/6_evaluation_centre.py",
        "app_pages/7_settings.py",
        "app_pages/8_documentation.py",
    ]
    for rel in pages:
        at = AppTest.from_file(str(ROOT / rel), default_timeout=15)
        at.run()
        assert not at.exception, f"Exception on {rel}: {at.exception}"
